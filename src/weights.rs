use crate::Error;
use burn::tensor::{Device, Tensor, TensorData};
use prost::{Message, bytes::Bytes};
use std::collections::HashMap;

// Only the ONNX parameter fields used by the pinned networks.
#[derive(Message)]
struct Model {
    #[prost(message, optional, tag = "7")]
    graph: Option<Graph>,
}

#[derive(Message)]
struct Graph {
    #[prost(message, repeated, tag = "5")]
    initializers: Vec<Parameter>,
    #[prost(message, repeated, tag = "1")]
    nodes: Vec<Node>,
}

#[derive(Message)]
struct Node {
    #[prost(string, repeated, tag = "1")]
    inputs: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    outputs: Vec<String>,
    #[prost(string, tag = "4")]
    operation: String,
    #[prost(message, repeated, tag = "5")]
    attributes: Vec<Attribute>,
}

#[derive(Message)]
struct Attribute {
    #[prost(message, optional, tag = "5")]
    tensor: Option<Parameter>,
}

#[derive(Message)]
struct Parameter {
    #[prost(int64, repeated, tag = "1")]
    dimensions: Vec<i64>,
    #[prost(int32, tag = "2")]
    data_type: i32,
    #[prost(string, tag = "8")]
    name: String,
    #[prost(bytes = "bytes", tag = "9")]
    raw: Bytes,
}

pub(crate) struct Weights(HashMap<String, Parameter>);

impl Weights {
    pub(crate) fn load(bytes: Vec<u8>) -> Result<Self, Error> {
        let graph = Model::decode(Bytes::from(bytes))
            .map_err(|error| Error::Model(error.to_string()))?
            .graph
            .ok_or_else(|| Error::Model("Missing ONNX graph".into()))?;
        let mut weights = Self(HashMap::with_capacity(graph.initializers.len()));
        for mut parameter in graph.initializers {
            weights.insert(std::mem::take(&mut parameter.name), parameter)?;
        }
        for node in graph.nodes {
            let Some(output) = node.outputs.into_iter().next() else {
                continue;
            };
            match node.operation.as_str() {
                "Constant" => {
                    if let Some(parameter) = node
                        .attributes
                        .into_iter()
                        .find_map(|attribute| attribute.tensor)
                    {
                        weights.insert(output, parameter)?;
                    }
                }
                "MatMul" => {
                    // The exporter gives transposed matrices numeric names. The output retains the layer path.
                    if let Some(name) = node.inputs.get(1)
                        && let Some(layer) = output.strip_suffix("/MatMul_output_0")
                        && let Some(parameter) = weights.0.remove(name)
                    {
                        let path = layer.trim_start_matches('/').replace('/', ".");
                        weights.insert(format!("{path}.weight"), parameter)?;
                    }
                }
                _ => {}
            }
        }
        Ok(weights)
    }

    fn insert(&mut self, name: String, parameter: Parameter) -> Result<(), Error> {
        if parameter.data_type == 1 && self.0.insert(name, parameter).is_some() {
            return Err(Error::Model("Duplicate ONNX parameter".into()));
        }
        Ok(())
    }

    pub(crate) fn take<const D: usize>(
        &mut self,
        name: &str,
        dims: [usize; D],
    ) -> Result<Tensor<D>, Error> {
        let parameter = self
            .0
            .remove(name)
            .ok_or_else(|| Error::Model(format!("Missing ONNX float parameter {name}")))?;
        if parameter.dimensions != dims.map(|size| size as i64)
            || parameter.raw.len() != dims.iter().product::<usize>() * 4
        {
            return Err(Error::Model(format!("Invalid shape or size for {name}")));
        }
        let data = parameter
            .raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        Ok(tensor(data, dims))
    }
}

pub(crate) struct Linear {
    weight: Tensor<2>,
    bias: Tensor<1>,
}

impl Linear {
    pub(crate) fn load(
        weights: &mut Weights,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self, Error> {
        let layer = name.strip_prefix("encoder.").unwrap_or(name);
        Ok(Self {
            weight: weights.take(&format!("{layer}.weight"), [input, output])?,
            bias: weights.take(&format!("{name}.bias"), [output])?,
        })
    }

    pub(crate) fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        burn::tensor::module::linear(input, self.weight.clone(), Some(self.bias.clone()))
    }
}

pub(crate) fn tensor<const D: usize>(data: Vec<f32>, dims: [usize; D]) -> Tensor<D> {
    Tensor::from_data(TensorData::new(data, dims), &Device::flex())
}

pub(crate) fn values<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>, Error> {
    tensor
        .try_into_data()
        .map_err(|error| Error::Model(format!("{error:?}")))?
        .try_into_vec::<f32>()
        .map_err(|error| Error::Model(format!("{error:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_missing_or_truncated_parameters_before_tensor_creation() {
        let parameter = Parameter {
            name: "gain".to_owned(),
            dimensions: vec![2],
            data_type: 1,
            raw: vec![0; 4].into(),
        };
        let mut weights = Weights(std::collections::HashMap::from([(
            parameter.name.clone(),
            parameter,
        )]));
        assert!(weights.take("bias", [1]).is_err());
        assert!(weights.take("gain", [2]).is_err());
    }
}
