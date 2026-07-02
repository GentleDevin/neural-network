import os
import numpy as np
from mindcv.data import create_dataset, create_transforms, create_loader
from mindcv.models import create_model
from mindcv.loss import create_loss
from mindcv.optim import create_optimizer
from mindcv.scheduler import create_scheduler
from mindspore import Model, LossMonitor, TimeMonitor, Tensor
from mindspore.train.serialization import save_checkpoint
from mindspore.nn import Accuracy
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, Callback
CONFIDENCE_THRESHOLD = 0.3
num_workers = 4
BASE_DIR = "/Users/Shared/Work/DevelopCode/AI/Study/neural-network/pets_datasets/datasets"

class EvalCallback(Callback):
    def __init__(self, model, eval_dataset, eval_interval=5):
        self.model = model
        self.eval_dataset = eval_dataset
        self.eval_interval = eval_interval
        self.best_acc = 0.0
    
    def step_end(self, run_context):
        cb_params = run_context.original_args()
        epoch = cb_params.cur_epoch_num
        if epoch % self.eval_interval == 0:
            res = self.model.eval(self.eval_dataset)
            acc = res['accuracy']
            print(f"\nEpoch {epoch} - Validation Accuracy: {acc:.4f}")
            if acc > self.best_acc:
                self.best_acc = acc
                save_checkpoint(cb_params.train_network, "./resnet50_pets_best.ckpt")
                print(f"  Best accuracy updated to {acc:.4f}, model saved!")

network = create_model(model_name='resnet50', num_classes=21, pretrained=True)

for param in network.parameters_dict().values():
    param.requires_grad = False

for i, (name, cell) in enumerate(network.cells_and_names()):
    if 'layer3' in name or 'layer4' in name:
        if hasattr(cell, 'parameters_dict'):
            for param in cell.parameters_dict().values():
                param.requires_grad = True

for param in network.classifier.parameters_dict().values():
    param.requires_grad = True

dataset_train = create_dataset(root=BASE_DIR, split='train', num_parallel_workers=num_workers, shuffle=True)
dataset_val = create_dataset(root=BASE_DIR, split='val', num_parallel_workers=num_workers, shuffle=False)

trans_train = create_transforms(
    dataset_name='ImageNet',
    image_resize=224,
    is_training=True,
    auto_augment='randaug'
)

trans_val = create_transforms(
    dataset_name='ImageNet',
    image_resize=224,
    is_training=False
)

loader_train = create_loader(
    dataset=dataset_train,
    batch_size=32,
    is_training=True,
    num_classes=21,
    transform=trans_train,
    num_parallel_workers=num_workers,
    drop_remainder=True,
    mixup=0.5,
    cutmix=0.2
)

loader_val = create_loader(
    dataset=dataset_val,
    batch_size=32,
    is_training=False,
    num_classes=21,
    transform=trans_val,
    num_parallel_workers=num_workers,
    drop_remainder=False
)

num_batches = loader_train.get_dataset_size()
epochs = 100

lr_scheduler = create_scheduler(
    scheduler='cosine_decay',
    lr=1e-4,
    min_lr=1e-7,
    warmup_epochs=10,
    num_epochs=epochs,
    steps_per_epoch=num_batches
)

opt = create_optimizer(
    network.trainable_params(),
    opt='adamw',
    lr=lr_scheduler,
    weight_decay=0.0001,
    eps=1e-8
)

loss = create_loss(name='CE', label_smoothing=0.1)

metrics = {'accuracy': Accuracy()}

config_ckpt = CheckpointConfig(
    save_checkpoint_steps=num_batches,
    keep_checkpoint_max=5,
    saved_network=network
)

ckpt_callback = ModelCheckpoint(
    prefix='resnet50_pets',
    directory='./ckpt',
    config=config_ckpt
)

loss_monitor = LossMonitor(per_print_times=5)
time_monitor = TimeMonitor(data_size=num_batches)

model = Model(network, loss_fn=loss, optimizer=opt, metrics=metrics)
eval_callback = EvalCallback(model, loader_val, eval_interval=5)

print(f"训练集大小: {loader_train.get_dataset_size()} batches")
print(f"验证集大小: {loader_val.get_dataset_size()} batches")
print(f"训练轮次: {epochs}")
print(f"可训练参数: {len(network.trainable_params())}")

print("开始训练...")
model.train(
    epochs,
    loader_train,
    callbacks=[loss_monitor, time_monitor, ckpt_callback, eval_callback],
    dataset_sink_mode=False
)

print("模型评估...")
res = model.eval(loader_val)
print("模型评估准确率:\n", res)