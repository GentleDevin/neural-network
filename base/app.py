import gradio as gr
import mindspore
import numpy as np
import logging
import os
import warnings
from mindspore import Tensor
from PIL import Image

from demo_main import *

warnings.filterwarnings('ignore')

file_handler = logging.FileHandler(os.path.join(os.path.dirname(__file__), 'app.log'), encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(logging.Formatter('%(levelname)s - %(message)s'))

logging.basicConfig(
    level=logging.DEBUG,
    handlers=[file_handler, stream_handler]
)
logger = logging.getLogger(__name__)

logging.getLogger('urllib3').setLevel(logging.WARNING)
logging.getLogger('asyncio').setLevel(logging.WARNING)
logging.getLogger('gradio').setLevel(logging.INFO)

CONFIDENCE_THRESHOLD = 0.3

def softmax(logits):
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / np.sum(exp_logits)

def predict(img_input):
    try:
        logger.info(f"开始预测...")
        
        if img_input is None:
            logger.error("输入为空")
            raise ValueError("请先选择或上传一张图片")
        
        if isinstance(img_input, str):
            img_ndarray = np.array(Image.open(img_input))
        elif isinstance(img_input, Image.Image):
            img_ndarray = np.array(img_input)
        elif isinstance(img_input, np.ndarray):
            img_ndarray = img_input
        else:
            img_ndarray = np.array(img_input)
        
        img = data_preprocess(img_ndarray)
        input_tensor = img.reshape((1, 3, 224, 224))
        
        logits = network(Tensor(input_tensor, dtype=mindspore.float32)).asnumpy()
        probabilities = softmax(logits[0])
        
        pred_idx = probabilities.argmax()
        confidence = probabilities[pred_idx]
        
        if confidence < CONFIDENCE_THRESHOLD:
            logger.info(f"预测结果: 暂时无法识别 (置信度: {confidence:.4f})")
            return {"暂时无法识别": 1.0}
        
        predict_label = label_list[pred_idx]
        logger.info(f"预测结果: {predict_label} (置信度: {confidence:.4f})")
        return {predict_label: float(confidence)}
    except Exception as e:
        logger.error(f"预测失败: {type(e).__name__} - {str(e)}")
        import traceback
        logger.debug(f"异常堆栈:\n{traceback.format_exc()}")
        raise

title = "基于resnet50的宠物分类系统"
desc = "这是一个基于华为mindspore框架，用resnet卷积神经网络，做一个宠物分类系统"

examples = [
    ['/Users/openclaw/Documents/AI/Data/Pre-trained/animal/images-2/cat/A_cute_fluffy_orange_tabby_cat_2026-07-01T03-40-05.png'],
    ['/Users/openclaw/Documents/AI/Data/Pre-trained/animal/images-2/diao/A_majestic_golden_eagle_callin_2026-07-01T03-43-50.png'],
    ['/Users/openclaw/Documents/AI/Data/Pre-trained/animal/images-2/hedgehog/A_cute_hedgehog_peeking_from_b_2026-07-01T04-51-10.png'],
    ['/Users/openclaw/Documents/AI/Data/Pre-trained/animal/images-2/yangtuo/A_cute_fluffy_alpaca_standing__2026-07-01T06-26-07.png']
]

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="filepath"),
    outputs=gr.Label(label="resnet50预测的类别为：", num_top_classes=1),
    examples=examples,
    examples_per_page=4,
    title=title,
    description=desc
)

if __name__ == "__main__":
    logger.info("启动Gradio服务...")
    share_url = demo.launch(server_name="127.0.0.1", server_port=7880, share=True)
    print(f"\n服务启动成功！")
    print(f"本地访问地址: http://localhost:7880")
    if share_url:
        print(f"外网访问地址: {share_url}")
