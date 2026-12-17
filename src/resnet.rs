use crate::{
    Error,
    weights::{Weights, tensor, values},
};
use burn::tensor::{Tensor, activation::relu, module::conv2d, ops::ConvOptions};

struct Convolution {
    kernel: Tensor<4>,
    bias: Tensor<1>,
    options: ConvOptions<2>,
}

impl Convolution {
    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        conv2d(
            input,
            self.kernel.clone(),
            Some(self.bias.clone()),
            self.options.clone(),
        )
    }
}

struct Residual {
    first: Convolution,
    second: Convolution,
    projection: Option<Convolution>,
}

pub(crate) struct ResNet {
    stem: Convolution,
    blocks: Vec<Residual>,
    projection: Tensor<2>,
    bias: Tensor<2>,
    center: Tensor<2>,
}

impl ResNet {
    pub(crate) fn load(mut weights: Weights) -> Result<Self, Error> {
        // The export numbers each fused convolution's output, kernel and bias consecutively.
        let mut identifier = 367;
        let mut convolution = |input, output, size, stride| -> Result<Convolution, Error> {
            let kernel = weights.take(&identifier.to_string(), [output, input, size, size])?;
            let bias = weights.take(&(identifier + 1).to_string(), [output])?;
            identifier += 3;
            Ok(Convolution {
                kernel,
                bias,
                options: ConvOptions::new([stride; 2], [size / 2; 2], [1; 2], 1),
            })
        };
        let stem = convolution(1, 32, 3, 1)?;
        let mut blocks = Vec::with_capacity(16);
        let mut channels = 32;
        for (output, count) in [(32, 3), (64, 4), (128, 6), (256, 3)] {
            for _ in 0..count {
                let stride = if channels == output { 1 } else { 2 };
                blocks.push(Residual {
                    first: convolution(channels, output, 3, stride)?,
                    second: convolution(output, output, 3, 1)?,
                    projection: if stride == 2 {
                        Some(convolution(channels, output, 1, 2)?)
                    } else {
                        None
                    },
                });
                channels = output;
            }
        }
        Ok(Self {
            stem,
            blocks,
            projection: weights.take("model.seg_1.weight", [256, 5120])?.transpose(),
            bias: weights.take("model.seg_1.bias", [256])?.reshape([1, 256]),
            center: weights.take("mean_vec", [256])?.reshape([1, 256]),
        })
    }

    pub(crate) fn forward(&self, features: Vec<f32>) -> Result<Vec<f32>, Error> {
        let frames = features.len() / 80;
        let input = tensor(features, [1, 1, frames, 80]).swap_dims(2, 3);
        let mut output = relu(self.stem.forward(input));
        for block in &self.blocks {
            let residual = block
                .second
                .forward(relu(block.first.forward(output.clone())));
            let shortcut = match &block.projection {
                Some(layer) => layer.forward(output),
                None => output,
            };
            output = relu(residual + shortcut);
        }
        let (variance, mean) = output.var_mean(3);
        let deviation = (variance + 1e-8).sqrt();
        let pooled = Tensor::cat(
            vec![mean.reshape([1, 2560]), deviation.reshape([1, 2560])],
            1,
        );
        values(pooled.matmul(self.projection.clone()) + self.bias.clone() - self.center.clone())
    }
}
