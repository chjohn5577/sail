use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    RecordBatchStream,
};
use datafusion_common::{internal_datafusion_err, Result};
use futures::Stream;

/// Physical operator implementing Spark-compatible Bernoulli sampling
/// (used by `randomSplit` and `sample(withReplacement=false, ...)`).
///
/// Unlike a plain row-filter expression, this operator seeds its RNG per
/// partition (`seed + partition_index`), matching Spark's
/// `BernoulliCellSampler` + `XORShiftRandom` behavior.
#[derive(Debug, Clone)]
pub struct BernoulliSampleExec {
    input: Arc<dyn ExecutionPlan>,
    lower_bound: f64,
    upper_bound: f64,
    seed: i64,
    schema: SchemaRef,
    properties: Arc<PlanProperties>,
}

impl BernoulliSampleExec {
    pub fn new(
        input: Arc<dyn ExecutionPlan>,
        lower_bound: f64,
        upper_bound: f64,
        seed: i64,
    ) -> Self {
        let schema = input.schema();
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            input.output_partitioning().clone(),
            input.pipeline_behavior(),
            input.boundedness(),
        ));
        Self {
            input,
            lower_bound,
            upper_bound,
            seed,
            schema,
            properties,
        }
    }

    pub fn input(&self) -> &Arc<dyn ExecutionPlan> {
        &self.input
    }
}

impl DisplayAs for BernoulliSampleExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "BernoulliSampleExec: lower={}, upper={}, seed={}",
            self.lower_bound, self.upper_bound, self.seed
        )
    }
}

impl ExecutionPlan for BernoulliSampleExec {
    fn name(&self) -> &str {
        "BernoulliSampleExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = children.as_slice() else {
            return Err(internal_datafusion_err!(
                "BernoulliSampleExec requires exactly one child"
            ));
        };
        Ok(Arc::new(Self::new(
            input.clone(),
            self.lower_bound,
            self.upper_bound,
            self.seed,
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        Ok(Box::pin(BernoulliSampleStream {
            input,
            schema: self.schema.clone(),
            lower_bound: self.lower_bound,
            upper_bound: self.upper_bound,
            seed: self.seed,
            partition,
        }))
    }
}

/// Placeholder stream — currently passes batches through unchanged.
/// Filtering logic (per-row Bernoulli decision via `SparkXorShiftRandom`,
/// seeded `seed + partition`) will be added in the next increment.
struct BernoulliSampleStream {
    input: SendableRecordBatchStream,
    schema: SchemaRef,
    #[allow(dead_code)]
    lower_bound: f64,
    #[allow(dead_code)]
    upper_bound: f64,
    #[allow(dead_code)]
    seed: i64,
    #[allow(dead_code)]
    partition: usize,
}

impl RecordBatchStream for BernoulliSampleStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl Stream for BernoulliSampleStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // TODO: apply Bernoulli sampling per row instead of passing through.
        self.input.as_mut().poll_next(cx)
    }
}
