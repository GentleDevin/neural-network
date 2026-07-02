import cv2
import numpy as np
import logging
import os

from mindcv.models import create_model
from mindspore.train.serialization import load_checkpoint, load_param_into_net

logger = logging.getLogger(__name__)

# 模型初始化：ResNet50，21个动物分类，加载预训练权重
network = create_model(model_name='resnet50', num_classes=21, pretrained=True)

# 训练保存的最优权重文件路径
checkpoint_path = os.path.join(os.path.dirname(__file__), "resnet50_pets_best.ckpt")
# 21类动物标签列表，和数据集文件夹名称一一对应
label_list = ["cat","diao","dog","duck","fox","goldfish","guinea-pig","hamster","hare","hedgehog","house","houzi","parrot","pig","raccoon","snake","songsu","wa","wugui","xiyi","yangtuo"]

# 加载训练好的模型权重
param_dict = load_checkpoint(checkpoint_path)
load_param_into_net(network, param_dict)
# 设置模型为推理模式（关闭dropout、batchnorm训练行为）
network.set_train(False)


def _crop_center(img, cropx, cropy):
    """中心裁剪函数，将图片从正中心裁剪为指定宽高"""
    y, x, _ = img.shape
    startx = x // 2 - (cropx // 2)
    starty = y // 2 - (cropy // 2)
    return img[starty:starty + cropy, startx:startx + cropx, :]


def _normalize(img, mean, std):
    """图像标准化：均值方差归一化，匹配训练预处理逻辑"""
    assert img.dtype != np.uint8
    mean = np.float64(np.array(mean).reshape(1, -1))
    stdinv = 1 / np.float64(np.array(std).reshape(1, -1))
    cv2.subtract(img, mean, img)
    cv2.multiply(img, stdinv, img)
    return img


def data_preprocess(img_ndarray):
    """完整图像预处理流水线，供Gradio predict推理函数调用"""
    try:
        logger.debug("开始图像预处理")
        target_size = (224, 224)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]

        h, w = img_ndarray.shape[:2]
        logger.debug(f"原始图像尺寸: {h}x{w}")
        scale = 256 / min(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        logger.debug(f"缩放后尺寸: {new_h}x{new_w}")
        
        img_resize = cv2.resize(img_ndarray, (new_w, new_h))
        img_crop = _crop_center(img_resize, target_size[0], target_size[1])
        logger.debug(f"裁剪后尺寸: {img_crop.shape}")

        img_float = img_crop.astype(np.float64) / 255.0
        logger.debug(f"浮点转换后数据类型: {img_float.dtype}")
        
        img_norm = _normalize(img_float, mean, std)
        logger.debug(f"标准化后形状: {img_norm.shape}")
        
        img_trans = np.transpose(img_norm, (2, 0, 1))
        logger.debug(f"通道转换后形状: {img_trans.shape}")
        logger.debug("图像预处理完成")
        return img_trans
    except Exception as e:
        logger.error(f"图像预处理失败: {type(e).__name__} - {str(e)}")
        import traceback
        logger.error(f"异常堆栈:\n{traceback.format_exc()}")
        raise