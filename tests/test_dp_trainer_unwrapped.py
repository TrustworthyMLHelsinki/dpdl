import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('opacus')

import torchmetrics
from opacus.data_loader import DPDataLoader
from opacus.optimizers import DistributedDPOptimizer
from torch.utils.data import DataLoader, TensorDataset

from dpdl.callbacks.base_callback import Callback
from dpdl.callbacks.callback_factory import CallbackHandler
from dpdl.models.model_base import ModelBase
from dpdl.trainer import ClassificationAdapter, DifferentiallyPrivateTrainer

N_SAMPLES = 32
BATCH_SIZE = 8


class _DataModule:
    def __init__(self, dataloaders):
        self._dataloaders = dataloaders
        self.batch_size = BATCH_SIZE

    def get_dataloader(self, name):
        return self._dataloaders.get(name)

    def set_dataloader(self, name, dataloader):
        self._dataloaders[name] = dataloader


class _RecordGradSamples(Callback):
    def __init__(self):
        super().__init__()
        self.shapes = []

    def on_train_physical_batch_end(self, trainer, batch_idx, batch, loss):
        self.shapes.append([p.grad_sample.shape for p in trainer.model.parameters()])


@pytest.fixture
def process_group(tmp_path):
    torch.distributed.init_process_group(
        'gloo',
        init_method=f'file://{tmp_path}/process_group',
        rank=0,
        world_size=1,
    )
    yield
    torch.distributed.destroy_process_group()


def _make_trainer(callback=None, **kwargs):
    torch.manual_seed(42)

    def metric():
        return torchmetrics.classification.MulticlassAccuracy(num_classes=2)

    model = ModelBase(
        model_instance=torch.nn.Linear(4, 2),
        output_dim=2,
        criterion=torch.nn.CrossEntropyLoss(),
        metrics={'train_metrics': metric(), 'valid_metrics': metric(), 'test_metrics': metric()},
    )
    dataset = TensorDataset(torch.randn(N_SAMPLES, 4), torch.randint(0, 2, (N_SAMPLES,)))
    datamodule = _DataModule({
        'train': DataLoader(dataset, batch_size=BATCH_SIZE),
        'test': DataLoader(dataset, batch_size=BATCH_SIZE),
    })

    params = {
        'noise_multiplier': 1.0,
        'target_delta': 1e-5,
        'epochs': None,
        'total_steps': 4,
        **kwargs,
    }

    return model, DifferentiallyPrivateTrainer(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        datamodule=datamodule,
        adapter=ClassificationAdapter(torch.device('cpu')),
        callback_handler=CallbackHandler([callback] if callback else []),
        physical_batch_size=BATCH_SIZE,
        validation_frequency=0,
        seed=42,
        device=torch.device('cpu'),
        **params,
    )


@pytest.mark.parametrize(
    'privacy_params',
    [
        pytest.param({'noise_multiplier': 1.0}, id='noise_multiplier'),
        pytest.param({'noise_multiplier': None, 'target_epsilon': 8.0}, id='target_epsilon'),
    ],
)
def test_model_is_not_wrapped(process_group, privacy_params):
    model, trainer = _make_trainer(**privacy_params)

    assert trainer.model is model
    assert trainer._unwrap_model() is model
    assert set(model.state_dict()) == {'model.weight', 'model.bias'}

    # the rest of the training objects are still private, and distributed
    assert isinstance(trainer.optimizer, DistributedDPOptimizer)
    assert isinstance(trainer.datamodule.get_dataloader('train'), DPDataLoader)
    assert trainer.get_noise_multiplier() > 0


def test_fit_samples_gradients_and_removes_hooks(process_group):
    callback = _RecordGradSamples()
    model, trainer = _make_trainer(callback=callback)

    trainer.fit()

    # per-sample gradients on the plain model: (n_samples, *parameter shape)
    assert callback.shapes
    for weight_shape, bias_shape in callback.shapes:
        assert weight_shape[1:] == (2, 4)
        assert bias_shape[1:] == (2,)

    # the accountant saw every step
    assert trainer.privacy_engine.accountant.history[0][2] == trainer.total_steps

    # nothing from Opacus is left on the model
    for parameter in model.parameters():
        assert not hasattr(parameter, 'grad_sample')
    for module in model.modules():
        assert not module._forward_hooks
        assert not module._backward_hooks
    assert not hasattr(model, 'autograd_grad_sample_hooks')

    # and the model still evaluates
    loss, _ = trainer.test()
    assert loss > 0


def test_saved_model_has_plain_keys(process_group, tmp_path):
    model, trainer = _make_trainer()
    trainer.fit()

    path = tmp_path / 'final_model.pt'
    trainer.save_model(path)

    assert set(torch.load(path)) == {'weight', 'bias'}


def test_fork_options_reach_opacus(process_group):
    # Stock Opacus silently ignores these, so make sure we are running on the fork.
    _, trainer = _make_trainer(total_steps=3, normalize_clipping=True)

    dataloader = trainer.datamodule.get_dataloader('train')

    assert len(dataloader) == 3
    assert dataloader.sample_rate == pytest.approx(BATCH_SIZE / N_SAMPLES)
    assert trainer.optimizer.normalize_clipping is True
