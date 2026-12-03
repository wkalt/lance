// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::builder::{ListBuilder, UInt32Builder};
use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, ListArray, RecordBatch};
use arrow_schema::{DataType, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use datafusion_physical_expr::{EquivalenceProperties, PhysicalExpr};
use futures::TryStreamExt;
use lance_arrow::{RecordBatchExt, SchemaExt};
use lance_core::utils::tokio::spawn_cpu;
use lance_index::vector::MATCH_INDEX_FIELD;
use lance_linalg::distance::DistanceType;

use crate::{Error, Result};

/// Per row of `vectors` and per query vector of `query`, the position in the
/// row of the vector closest to it; ties go to the first. A null or empty row
/// gets a null list.
pub fn match_indices(
    query: &dyn Array,
    vectors: &ListArray,
    distance_type: DistanceType,
) -> Result<ListArray> {
    let DataType::FixedSizeList(_, dim) = vectors.value_type() else {
        return Err(Error::invalid_input(format!(
            "match index needs a multivector column, got {}",
            vectors.data_type()
        )));
    };
    let dim = dim as usize;
    if dim == 0 || !query.len().is_multiple_of(dim) {
        return Err(Error::invalid_input(format!(
            "query has {} values, which is not a multiple of the vector dimension {dim}",
            query.len()
        )));
    }
    let mut matches = ListBuilder::new(UInt32Builder::new());
    for row in 0..vectors.len() {
        if vectors.is_null(row) || vectors.value_length(row) == 0 {
            matches.append_null();
            continue;
        }
        let row_vectors = vectors.value(row);
        for token in 0..query.len() / dim {
            let distances = distance_type.batch(
                query.slice(token * dim, dim).as_ref(),
                row_vectors.as_fixed_size_list(),
            )?;
            let closest = distances
                .iter()
                .enumerate()
                .filter_map(|(position, distance)| Some((position, distance?)))
                .filter(|(_, distance)| !distance.is_nan())
                .fold(None, |best: Option<(usize, f32)>, next| match best {
                    Some(best) if best.1 <= next.1 => Some(best),
                    _ => Some(next),
                });
            matches
                .values()
                .append_option(closest.map(|(position, _)| position as u32));
        }
        matches.append(true);
    }
    Ok(matches.finish())
}

/// Appends [`MATCH_INDEX_COL`](lance_index::vector::MATCH_INDEX_COL) to rows
/// that carry their multivector, by scoring every vector of each row.
///
/// This is the exact path: the planner uses it for the final rows of a search
/// whose index does not report the match itself.
#[derive(Debug)]
pub struct MatchIndexExec {
    input: Arc<dyn ExecutionPlan>,
    column: String,
    query: ArrayRef,
    distance_type: DistanceType,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
}

impl MatchIndexExec {
    pub fn try_new(
        input: Arc<dyn ExecutionPlan>,
        column: &str,
        query: ArrayRef,
        distance_type: DistanceType,
    ) -> Result<Self> {
        let schema = Arc::new(
            input
                .schema()
                .as_ref()
                .try_with_column(MATCH_INDEX_FIELD.clone())?,
        );
        let properties = Arc::new(
            input
                .properties()
                .as_ref()
                .clone()
                .with_eq_properties(EquivalenceProperties::new(schema.clone())),
        );
        Ok(Self {
            input,
            column: column.to_string(),
            query,
            distance_type,
            schema,
            properties,
        })
    }
}

impl DisplayAs for MatchIndexExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "MatchIndex: column={}, metric={}",
            self.column, self.distance_type
        )
    }
}

impl ExecutionPlan for MatchIndexExec {
    fn name(&self) -> &str {
        "MatchIndexExec"
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children
            .try_into()
            .map_err(|_| DataFusionError::Internal("MatchIndexExec requires one child".into()))?;
        Ok(Arc::new(Self::try_new(
            input,
            &self.column,
            self.query.clone(),
            self.distance_type,
        )?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let (column, query, distance_type) =
            (self.column.clone(), self.query.clone(), self.distance_type);
        let stream = input.and_then(move |batch| {
            let (column, query) = (column.clone(), query.clone());
            async move {
                spawn_cpu(move || with_match_index(batch, &column, query.as_ref(), distance_type))
                    .await
                    .map_err(DataFusionError::from)
            }
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema.clone(),
            stream,
        )))
    }
}

fn with_match_index(
    batch: RecordBatch,
    column: &str,
    query: &dyn Array,
    distance_type: DistanceType,
) -> Result<RecordBatch> {
    let vectors = batch.column_by_qualified_name(column).ok_or_else(|| {
        Error::internal(format!(
            "MatchIndexExec input has no column {column}: {}",
            batch.schema()
        ))
    })?;
    let vectors = vectors.as_list_opt::<i32>().ok_or_else(|| {
        Error::invalid_input(format!(
            "match index needs a multivector column, got {}",
            vectors.data_type()
        ))
    })?;
    let matches = match_indices(query, vectors, distance_type)?;
    Ok(batch.try_with_column(MATCH_INDEX_FIELD.clone(), Arc::new(matches))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::types::UInt32Type;
    use arrow_array::{FixedSizeListArray, Float32Array};
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::Field;
    use lance_arrow::FixedSizeListArrayExt;

    #[test]
    fn match_indices_reports_the_closest_vector_per_query_vector() {
        // Rows: [(0,1), (1,0)], null, [], [(1,0), (1,0), (0,1)].
        let values = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![0., 1., 1., 0., 9., 9., 1., 0., 1., 0., 0., 1.]),
            2,
        )
        .unwrap();
        let vectors = ListArray::new(
            Arc::new(Field::new("item", values.data_type().clone(), true)),
            OffsetBuffer::from_lengths([2, 1, 0, 3]),
            Arc::new(values),
            Some(NullBuffer::from(vec![true, false, true, true])),
        );
        let query = Float32Array::from(vec![1., 0., 0., 1.]);

        let matches = match_indices(&query, &vectors, DistanceType::L2).unwrap();

        let expected = ListArray::from_iter_primitive::<UInt32Type, _, _>(vec![
            Some(vec![Some(1), Some(0)]),
            None,
            None,
            Some(vec![Some(0), Some(2)]),
        ]);
        assert_eq!(matches, expected);
        assert!(match_indices(&Float32Array::from(vec![1.]), &vectors, DistanceType::L2).is_err());
    }
}
