import pytest
import torch
from torch import nn
from torch.nn import functional as F

from dpdl.configurationmanager import Configuration
from dpdl.models.model_base import ModelBase


class TokenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(p=1)
        self.head = nn.Linear(2, 3)

    def get_classifier(self):
        return self.head

    def forward_features(self, images):
        return self.dropout(images)

    def forward_head(self, tokens, pre_logits=False):
        pooled = tokens.mean(dim=1)
        return pooled if pre_logits else self.head(pooled)

    def forward(self, images):
        return self.forward_head(self.forward_features(images))


@pytest.mark.parametrize('cache', [False, True])
@pytest.mark.parametrize('normalize', [False, True])
def test_feature_options_are_independent(cache, normalize):
    config = Configuration(command='train', peft='head-only',
                           normalize_features=normalize, cache_features=cache)
    encoder = TokenEncoder()
    model = ModelBase(encoder, criterion=nn.CrossEntropyLoss(),
                      use_feature_cache=config.cache_features,
                      normalize_features=config.normalize_features)
    # Pool then normalize. The two examples have different norms and the third is zero.
    x = torch.tensor([[[6., 0.], [0., 8.]], [[0., -2.], [0., -4.]], [[0., 0.], [0., 0.]]])
    model.eval()
    features = model.forward_features(x)
    pooled = x.mean(dim=1)
    expected = F.normalize(pooled, dim=1) if normalize else pooled
    torch.testing.assert_close(features, expected if normalize else x)
    if normalize:
        torch.testing.assert_close(features.norm(dim=1), torch.tensor([1., 1., 0.]))
    logits = model(features if cache else x)
    torch.testing.assert_close(logits, encoder.head(expected))
    torch.testing.assert_close(logits[-1], encoder.head.bias)
    logits.sum().backward()
    torch.testing.assert_close(encoder.head.weight.grad, expected.sum(dim=0).expand(3, -1))


def test_normalization_alone_does_not_require_a_frozen_encoder():
    config = Configuration(command='train', normalize_features=True)
    assert not config.cache_features
    encoder = TokenEncoder()
    model = ModelBase(encoder, criterion=nn.CrossEntropyLoss(), normalize_features=True)
    model.train()
    assert encoder.dropout.training
    encoder.dropout.p = 0
    x = torch.randn(4, 3, 2, requires_grad=True)
    model(x).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_normalize_features_with_pooled_conv_classifier():
    encoder = TokenEncoder()
    encoder.head = nn.Conv2d(2, 3, kernel_size=1)
    model = ModelBase(encoder, criterion=nn.CrossEntropyLoss(), normalize_features=True).eval()
    x = torch.randn(4, 3, 2)
    expected = encoder.head(F.normalize(x.mean(dim=1), dim=1)[:, :, None, None])
    torch.testing.assert_close(model(x), expected.flatten(1))


def test_normalize_features_rejects_unsupported_models():
    with pytest.raises(ValueError, match='image classification'):
        Configuration(command='train', task='CausalLM', normalize_features=True)
    encoder = TokenEncoder()
    encoder.head = nn.Identity()
    with pytest.raises(ValueError, match='classifier'):
        ModelBase(encoder, criterion=nn.CrossEntropyLoss(), normalize_features=True)
