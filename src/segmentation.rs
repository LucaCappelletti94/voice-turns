use burn::tensor::{
    Device, Tensor,
    activation::{leaky_relu, log_softmax, sigmoid},
    module::{conv1d, max_pool1d},
    ops::{ConvOptions, MaxPoolOptions},
};

use crate::{
    Error,
    weights::{Linear, Weights, tensor, values},
};

struct InstanceNorm {
    scale: Tensor<3>,
    bias: Tensor<3>,
}

impl InstanceNorm {
    fn load(weights: &mut Weights, name: &str, channels: usize) -> Result<Self, Error> {
        Ok(Self {
            scale: weights
                .take(&format!("{name}.weight"), [channels])?
                .reshape([1, channels, 1]),
            bias: weights
                .take(&format!("{name}.bias"), [channels])?
                .reshape([1, channels, 1]),
        })
    }

    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let centered = input.clone() - input.mean_dim(2);
        let variance = centered.clone().square().mean_dim(2);
        centered / (variance + 0.00001).sqrt() * self.scale.clone() + self.bias.clone()
    }
}

struct Convolution {
    weight: Tensor<3>,
    bias: Tensor<1>,
    normalization: InstanceNorm,
}

impl Convolution {
    fn load(weights: &mut Weights, layer: usize, input_channels: usize) -> Result<Self, Error> {
        Ok(Self {
            weight: weights.take(
                &format!("sincnet.conv1d.{layer}.weight"),
                [60, input_channels, 5],
            )?,
            bias: weights.take(&format!("sincnet.conv1d.{layer}.bias"), [60])?,
            normalization: InstanceNorm::load(weights, &format!("sincnet.norm1d.{layer}"), 60)?,
        })
    }

    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let output = conv1d(
            input,
            self.weight.clone(),
            Some(self.bias.clone()),
            ConvOptions::new([1], [0], [1], 1),
        );
        leaky_relu(
            self.normalization
                .forward(max_pool1d(output, MaxPoolOptions::new([3]))),
            0.01,
        )
    }
}

struct BidirectionalLstm {
    input_weight: Tensor<3>,
    recurrent_weight: Tensor<3>,
    bias: Tensor<3>,
}

impl BidirectionalLstm {
    fn load(weights: &mut Weights, number: usize, input_channels: usize) -> Result<Self, Error> {
        let bias = weights.take(&format!("onnx::LSTM_{number}"), [2, 1024])?;
        Ok(Self {
            input_weight: weights
                .take(
                    &format!("onnx::LSTM_{}", number + 1),
                    [2, 512, input_channels],
                )?
                .swap_dims(1, 2),
            recurrent_weight: weights
                .take(&format!("onnx::LSTM_{}", number + 2), [2, 512, 128])?
                .swap_dims(1, 2),
            bias: (bias.clone().narrow(1, 0, 512) + bias.narrow(1, 512, 512)).reshape([2, 1, 512]),
        })
    }

    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let frames = input.dims()[1];
        let projected = Tensor::cat(vec![input.clone(), input.flip([1])], 0)
            .matmul(self.input_weight.clone())
            + self.bias.clone();
        let mut hidden = Tensor::zeros([2, 1, 128], &Device::flex());
        let mut cell = hidden.clone();
        let mut outputs = Vec::with_capacity(frames);
        for frame in 0..frames {
            let gates = projected.clone().narrow(1, frame, 1)
                + hidden.matmul(self.recurrent_weight.clone());
            let input_gate = sigmoid(gates.clone().narrow(2, 0, 128));
            let output_gate = sigmoid(gates.clone().narrow(2, 128, 128));
            let forget_gate = sigmoid(gates.clone().narrow(2, 256, 128));
            let candidate = gates.narrow(2, 384, 128).tanh();
            cell = forget_gate * cell + input_gate * candidate;
            hidden = output_gate * cell.clone().tanh();
            outputs.push(hidden.clone());
        }
        let output = Tensor::cat(outputs, 1);
        Tensor::cat(
            vec![
                output.clone().narrow(0, 0, 1),
                output.narrow(0, 1, 1).flip([1]),
            ],
            2,
        )
    }
}

pub(crate) struct Segmentation {
    waveform_normalization: InstanceNorm,
    sinc_weight: Tensor<3>,
    sinc_normalization: InstanceNorm,
    convolutions: [Convolution; 2],
    recurrent: [BidirectionalLstm; 4],
    linear: [Linear; 2],
    classifier: Linear,
}

impl Segmentation {
    pub(crate) fn load(mut weights: Weights) -> Result<Self, Error> {
        Ok(Self {
            waveform_normalization: InstanceNorm::load(&mut weights, "sincnet.wav_norm1d", 1)?,
            sinc_weight: weights.take("/sincnet/conv1d.0/Concat_2_output_0", [80, 1, 251])?,
            sinc_normalization: InstanceNorm::load(&mut weights, "sincnet.norm1d.0", 80)?,
            convolutions: [
                Convolution::load(&mut weights, 1, 80)?,
                Convolution::load(&mut weights, 2, 60)?,
            ],
            recurrent: [
                BidirectionalLstm::load(&mut weights, 783, 60)?,
                BidirectionalLstm::load(&mut weights, 826, 256)?,
                BidirectionalLstm::load(&mut weights, 869, 256)?,
                BidirectionalLstm::load(&mut weights, 912, 256)?,
            ],
            linear: [
                Linear::load(&mut weights, "linear.0", 256, 128)?,
                Linear::load(&mut weights, "linear.1", 128, 128)?,
            ],
            classifier: Linear::load(&mut weights, "classifier", 128, 7)?,
        })
    }

    pub(crate) fn forward(&self, samples: &[f32]) -> Result<Vec<f32>, Error> {
        if samples.len() < 1600 {
            return Err(Error::Model(
                "Segmentation requires at least 1600 samples".into(),
            ));
        }
        let input = self
            .waveform_normalization
            .forward(tensor(samples.to_vec(), [1, 1, samples.len()]));
        let output = conv1d(
            input,
            self.sinc_weight.clone(),
            None,
            ConvOptions::new([10], [0], [1], 1),
        )
        .abs();
        let mut output = leaky_relu(
            self.sinc_normalization
                .forward(max_pool1d(output, MaxPoolOptions::new([3]))),
            0.01,
        );
        for convolution in &self.convolutions {
            output = convolution.forward(output);
        }
        output = output.swap_dims(1, 2);
        for recurrent in &self.recurrent {
            output = recurrent.forward(output);
        }
        for linear in &self.linear {
            output = leaky_relu(linear.forward(output), 0.01);
        }
        values(log_softmax(self.classifier.forward(output), 2))
    }
}
