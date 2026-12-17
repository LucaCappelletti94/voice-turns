use burn::tensor::{
    Device, Tensor,
    activation::{log_softmax, relu, sigmoid, softmax},
    module::{batch_norm, conv1d, conv2d, linear},
    ops::ConvOptions,
};

use crate::{
    Error,
    weights::{Linear, Weights, tensor, values},
};

const CHANNELS: usize = 176;
const HEADS: usize = 4;
const HEAD_WIDTH: usize = CHANNELS / HEADS;
const POSITION_LIMIT: usize = 5000;

pub(crate) struct Conformer {
    subsampling: [(Tensor<4>, Tensor<1>); 2],
    projection: Linear,
    positions: Tensor<3>,
    layers: Vec<Layer>,
    decoder: Convolution,
}

impl Conformer {
    pub(crate) fn load(mut weights: Weights) -> Result<Self, Error> {
        let subsampling = [
            (
                weights.take("encoder.pre_encode.conv.0.weight", [CHANNELS, 1, 3, 3])?,
                weights.take("encoder.pre_encode.conv.0.bias", [CHANNELS])?,
            ),
            (
                weights.take(
                    "encoder.pre_encode.conv.2.weight",
                    [CHANNELS, CHANNELS, 3, 3],
                )?,
                weights.take("encoder.pre_encode.conv.2.bias", [CHANNELS])?,
            ),
        ];
        let projection = Linear::load(&mut weights, "encoder.pre_encode.out", 3520, CHANNELS)?;
        let positions = weights.take("onnx::Slice_714", [1, 9999, CHANNELS])?;
        let layers = (0..16)
            .map(|index| Layer::load(&mut weights, index))
            .collect::<Result<_, _>>()?;
        let decoder = Convolution::load(
            &mut weights,
            "decoder.decoder_layers.0",
            CHANNELS,
            1025,
            1,
            1,
        )?;
        Ok(Self {
            subsampling,
            projection,
            positions,
            layers,
            decoder,
        })
    }

    pub(crate) fn forward(&self, features: Vec<f32>) -> Result<Vec<f32>, Error> {
        if features.is_empty() || !features.len().is_multiple_of(80) {
            return Err(Error::Model(
                "Conformer requires nonempty 80-band features".into(),
            ));
        }
        let frames = features.len() / 80;
        let encoded_frames = frames.div_ceil(4);
        if encoded_frames > POSITION_LIMIT {
            return Err(Error::Model(
                "Conformer features exceed the positional encoding length".into(),
            ));
        }
        let mut hidden = tensor(features, [1, 80, frames])
            .swap_dims(1, 2)
            .reshape([1, 1, frames, 80]);
        for (weight, bias) in &self.subsampling {
            hidden = relu(conv2d(
                hidden,
                weight.clone(),
                Some(bias.clone()),
                ConvOptions::new([2, 2], [1, 1], [1, 1], 1),
            ));
        }
        let mut hidden = self
            .projection
            .forward(
                hidden
                    .permute([0, 2, 1, 3])
                    .reshape([1, encoded_frames, 3520]),
            )
            * (CHANNELS as f32).sqrt();
        let positions = self.positions.clone().slice([
            0..1,
            POSITION_LIMIT - encoded_frames..POSITION_LIMIT + encoded_frames - 1,
            0..CHANNELS,
        ]);
        for layer in &self.layers {
            hidden = layer.forward(hidden, positions.clone());
        }
        values(log_softmax(
            self.decoder.forward(hidden.swap_dims(1, 2)).swap_dims(1, 2),
            2,
        ))
    }
}

struct Norm {
    weight: Tensor<1>,
    bias: Tensor<1>,
}

impl Norm {
    fn load(weights: &mut Weights, name: &str) -> Result<Self, Error> {
        Ok(Self {
            weight: weights.take(&format!("{name}.mod.weight"), [CHANNELS])?,
            bias: weights.take(&format!("{name}.mod.bias"), [CHANNELS])?,
        })
    }

    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let centered = input.clone() - input.mean_dim(2);
        let variance = (centered.clone() * centered.clone()).mean_dim(2);
        centered / (variance + 1e-5).sqrt() * self.weight.clone().reshape([1, 1, CHANNELS])
            + self.bias.clone().reshape([1, 1, CHANNELS])
    }
}

struct FeedForward {
    norm: Norm,
    expand: Linear,
    project: Linear,
}

impl FeedForward {
    fn load(weights: &mut Weights, prefix: &str, index: usize) -> Result<Self, Error> {
        let name = format!("{prefix}.feed_forward{index}");
        Ok(Self {
            norm: Norm::load(weights, &format!("{prefix}.norm_feed_forward{index}"))?,
            expand: Linear::load(weights, &format!("{name}.linear1"), CHANNELS, 704)?,
            project: Linear::load(weights, &format!("{name}.linear2"), 704, CHANNELS)?,
        })
    }

    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let hidden = self.expand.forward(self.norm.forward(input.clone()));
        input + self.project.forward(swish(hidden)) * 0.5
    }
}

struct Attention {
    norm: Norm,
    query: Linear,
    key: Linear,
    value: Linear,
    position: Tensor<2>,
    content_bias: Tensor<4>,
    position_bias: Tensor<4>,
    output: Linear,
}

impl Attention {
    fn load(weights: &mut Weights, prefix: &str) -> Result<Self, Error> {
        let name = format!("{prefix}.self_attn");
        Ok(Self {
            norm: Norm::load(weights, &format!("{prefix}.norm_self_att"))?,
            query: Linear::load(weights, &format!("{name}.linear_q"), CHANNELS, CHANNELS)?,
            key: Linear::load(weights, &format!("{name}.linear_k"), CHANNELS, CHANNELS)?,
            value: Linear::load(weights, &format!("{name}.linear_v"), CHANNELS, CHANNELS)?,
            position: weights.take(
                &format!("{}.linear_pos.weight", name.trim_start_matches("encoder.")),
                [CHANNELS, CHANNELS],
            )?,
            content_bias: weights
                .take(&format!("{name}.pos_bias_u"), [HEADS, HEAD_WIDTH])?
                .reshape([1, 1, HEADS, HEAD_WIDTH]),
            position_bias: weights
                .take(&format!("{name}.pos_bias_v"), [HEADS, HEAD_WIDTH])?
                .reshape([1, 1, HEADS, HEAD_WIDTH]),
            output: Linear::load(weights, &format!("{name}.linear_out"), CHANNELS, CHANNELS)?,
        })
    }

    fn forward(&self, input: Tensor<3>, positions: Tensor<3>) -> Tensor<3> {
        let frames = input.dims()[1];
        let position_frames = 2 * frames - 1;
        let hidden = self.norm.forward(input.clone());
        let query = self
            .query
            .forward(hidden.clone())
            .reshape([1, frames, HEADS, HEAD_WIDTH]);
        let key = self
            .key
            .forward(hidden.clone())
            .reshape([1, frames, HEADS, HEAD_WIDTH])
            .permute([0, 2, 3, 1]);
        let value = self
            .value
            .forward(hidden)
            .reshape([1, frames, HEADS, HEAD_WIDTH])
            .permute([0, 2, 1, 3]);
        let position = linear(positions, self.position.clone(), None)
            .reshape([1, position_frames, HEADS, HEAD_WIDTH])
            .permute([0, 2, 3, 1]);
        let content_scores = (query.clone() + self.content_bias.clone())
            .permute([0, 2, 1, 3])
            .matmul(key);
        let position_scores = (query + self.position_bias.clone())
            .permute([0, 2, 1, 3])
            .matmul(position);
        let shifted = Tensor::cat(
            vec![
                Tensor::zeros([1, HEADS, frames, 1], &Device::flex()),
                position_scores,
            ],
            3,
        )
        .reshape([1, HEADS, position_frames + 1, frames])
        .slice([0..1, 0..HEADS, 1..position_frames + 1, 0..frames])
        .reshape([1, HEADS, frames, position_frames])
        .slice([0..1, 0..HEADS, 0..frames, 0..frames]);
        let context = softmax((content_scores + shifted) / (HEAD_WIDTH as f32).sqrt(), 3)
            .matmul(value)
            .permute([0, 2, 1, 3])
            .reshape([1, frames, CHANNELS]);
        input + self.output.forward(context)
    }
}

struct Convolution {
    weight: Tensor<3>,
    bias: Tensor<1>,
    options: ConvOptions<1>,
}

impl Convolution {
    fn load(
        weights: &mut Weights,
        name: &str,
        input: usize,
        output: usize,
        kernel: usize,
        groups: usize,
    ) -> Result<Self, Error> {
        Ok(Self {
            weight: weights.take(&format!("{name}.weight"), [output, input / groups, kernel])?,
            bias: weights.take(&format!("{name}.bias"), [output])?,
            options: ConvOptions::new([1], [kernel / 2], [1], groups),
        })
    }

    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        conv1d(
            input,
            self.weight.clone(),
            Some(self.bias.clone()),
            self.options.clone(),
        )
    }
}

struct ConvolutionModule {
    norm: Norm,
    expand: Convolution,
    depthwise: Convolution,
    batch_weight: Tensor<1>,
    batch_bias: Tensor<1>,
    batch_mean: Tensor<1>,
    batch_variance: Tensor<1>,
    project: Convolution,
}

impl ConvolutionModule {
    fn load(weights: &mut Weights, prefix: &str) -> Result<Self, Error> {
        let name = format!("{prefix}.conv");
        Ok(Self {
            norm: Norm::load(weights, &format!("{prefix}.norm_conv"))?,
            expand: Convolution::load(
                weights,
                &format!("{name}.pointwise_conv1"),
                CHANNELS,
                CHANNELS * 2,
                1,
                1,
            )?,
            depthwise: Convolution::load(
                weights,
                &format!("{name}.depthwise_conv"),
                CHANNELS,
                CHANNELS,
                31,
                CHANNELS,
            )?,
            batch_weight: weights.take(&format!("{name}.batch_norm.mod.weight"), [CHANNELS])?,
            batch_bias: weights.take(&format!("{name}.batch_norm.mod.bias"), [CHANNELS])?,
            batch_mean: weights.take(&format!("{name}.batch_norm.mod.running_mean"), [CHANNELS])?,
            batch_variance: weights
                .take(&format!("{name}.batch_norm.mod.running_var"), [CHANNELS])?,
            project: Convolution::load(
                weights,
                &format!("{name}.pointwise_conv2"),
                CHANNELS,
                CHANNELS,
                1,
                1,
            )?,
        })
    }

    fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let frames = input.dims()[1];
        let hidden = self
            .expand
            .forward(self.norm.forward(input.clone()).swap_dims(1, 2));
        let gated = hidden.clone().slice([0..1, 0..CHANNELS, 0..frames])
            * sigmoid(hidden.slice([0..1, CHANNELS..CHANNELS * 2, 0..frames]));
        let normalized = batch_norm(
            self.depthwise.forward(gated),
            self.batch_weight.clone(),
            self.batch_bias.clone(),
            self.batch_mean.clone(),
            self.batch_variance.clone(),
            1e-5,
        );
        input + self.project.forward(swish(normalized)).swap_dims(1, 2)
    }
}

struct Layer {
    first: FeedForward,
    attention: Attention,
    convolution: ConvolutionModule,
    second: FeedForward,
    norm: Norm,
}

impl Layer {
    fn load(weights: &mut Weights, index: usize) -> Result<Self, Error> {
        let prefix = format!("encoder.layers.{index}");
        Ok(Self {
            first: FeedForward::load(weights, &prefix, 1)?,
            attention: Attention::load(weights, &prefix)?,
            convolution: ConvolutionModule::load(weights, &prefix)?,
            second: FeedForward::load(weights, &prefix, 2)?,
            norm: Norm::load(weights, &format!("{prefix}.norm_out"))?,
        })
    }

    fn forward(&self, input: Tensor<3>, positions: Tensor<3>) -> Tensor<3> {
        let hidden = self.first.forward(input);
        let hidden = self.attention.forward(hidden, positions);
        let hidden = self.convolution.forward(hidden);
        self.norm.forward(self.second.forward(hidden))
    }
}

fn swish(input: Tensor<3>) -> Tensor<3> {
    input.clone() * sigmoid(input)
}
