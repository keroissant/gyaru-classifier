"""
ギャル判定AI - Gradioデモアプリ
EfficientNet-B0ベースの二値分類器 + GradCAMによる判断根拠の可視化
"""

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import transforms, models
import gradio as gr
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ===== 設定 =====
MODEL_PATH = "model.pth"
TARGET_SIZE = 384
CLASS_NAMES = ["gyaru", "not_gyaru"]  # 学習時のclass_to_idxと同じ順序

# ===== デバイス =====
device = "cuda" if torch.cuda.is_available() else "cpu"

# ===== モデル読み込み =====
def load_model():
    model = models.efficientnet_b0()
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()
    return model

model = load_model()

# ===== GradCAMセットアップ =====
target_layers = [model.features[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

# ===== 前処理 =====
def pad_to_square(img, size=TARGET_SIZE):
    """学習時と同じパディング処理"""
    img = img.convert("RGB")
    img.thumbnail((size, size), Image.LANCZOS)
    w, h = img.size
    pad_w = (size - w) // 2
    pad_h = (size - h) // 2
    return ImageOps.expand(
        img,
        (pad_w, pad_h, size - w - pad_w, size - h - pad_h),
        fill=0,
    )

infer_transform = transforms.Compose([
    transforms.Resize((TARGET_SIZE, TARGET_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ===== 推論関数 =====
def predict(image):
    if image is None:
        return None, None, "画像をアップロードしてください"

    # PILで開く
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    # 前処理
    img_padded = pad_to_square(image)
    tensor = infer_transform(img_padded).unsqueeze(0).to(device)

    # 推論
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
    gyaru_prob = probs[0].item() * 100

    # GradCAM (gyaruクラスへの寄与を可視化)
    targets = [ClassifierOutputTarget(0)]
    grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]
    rgb_img = np.array(img_padded).astype(np.float32) / 255.0
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    # 判定コメント
    if gyaru_prob >= 80:
        comment = f"ギャル度 {gyaru_prob:.1f}% - これはギャル"
    elif gyaru_prob >= 50:
        comment = f"ギャル度 {gyaru_prob:.1f}% - ややギャル寄り"
    elif gyaru_prob >= 20:
        comment = f"ギャル度 {gyaru_prob:.1f}% - あまりギャルではない"
    else:
        comment = f"ギャル度 {gyaru_prob:.1f}% - ギャルではない"

    return img_padded, Image.fromarray(visualization), comment

# ===== UIレイアウト =====
description = """
# ギャル判定AI

美少女イラストを入れると「ギャル度」を判定します。
さらにGradCAMで「モデルが画像のどこを見て判定したか」も可視化します。

**注意事項**
- 個人プロジェクト・ギャグ用途です
- Danbooru2024 SFWデータセットで学習しています
- バリデーション精度は約82%です
- 商用利用不可

詳細はブログ記事をご覧ください。
"""

with gr.Blocks(title="ギャル判定AI") as demo:
    gr.Markdown(description)

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="判定したいイラスト", type="pil")
            submit_btn = gr.Button("判定する", variant="primary")

        with gr.Column():
            result_text = gr.Textbox(label="判定結果")
            with gr.Row():
                output_original = gr.Image(label="入力（パディング後）")
                output_gradcam = gr.Image(label="GradCAM (モデルが見ている場所)")

    submit_btn.click(
        fn=predict,
        inputs=[input_image],
        outputs=[output_original, output_gradcam, result_text],
    )

if __name__ == "__main__":
    demo.launch()
