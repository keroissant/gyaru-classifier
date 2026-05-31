# ギャル判定AI

美少女イラストを入れると「ギャル度」を判定する画像分類モデルです。
GradCAMで「モデルが画像のどこを見て判定したか」を可視化します。

完全にギャグ用途の個人プロジェクトですが、データセットバイアスやモデル解釈性について学べる題材として作りました。

## デモ

Hugging Face Spaces で動くデモを公開しています。

→ [デモを試す](https://huggingface.co/spaces/keroissant/gyaru-classifier)

## ブログ記事

このプロジェクトの背景と考察はnoteに書きました。

→ [機械学習で追求する『オタクが好きなギャル』の特徴](https://note.com/ample_tiger9002/n/n586c1efb8246)

## 技術スタック

- Python 3.11
- PyTorch + torchvision (EfficientNet-B0)
- pytorch-grad-cam
- Gradio
- 学習データ: Danbooru2024 SFW (cheesechaser経由)

## モデル概要

- ベースモデル: EfficientNet-B0 (ImageNet pretrained)
- 二値分類: gyaru / not_gyaru
- 入力サイズ: 384×384 (パディングでアスペクト比維持)
- 学習データ: 各クラス1000枚、計2000枚
- バリデーション精度: 約82%

## ローカルでの実行

```bash
git clone https://github.com/keroissant/gyaru-classifier.git
cd gyaru-classifier
pip install -r requirements.txt

# model.pth を別途配置(リポジトリには含まれていません)
python app.py
```

ブラウザで `http://localhost:7860` を開いてください。

## ファイル構成

```
gyaru-classifier/
├── app.py            # Gradioアプリ
├── requirements.txt  # 依存パッケージ
├── README.md
└── .gitignore
```

学習用スクリプトとモデル重みはリポジトリには含めていません。
学習データの著作権配慮のためです。

## 注意事項

- 個人プロジェクト・ギャグ用途として作っています
- 商用利用は不可です
- 学習データの著作権は各絵師に帰属します
- 判定結果はあくまでモデルの出力であり、「ギャル」の本質を示すものではありません

## ライセンス

コード部分はMITライセンスです。
モデル重みおよび学習データに関しては、Danbooruのコンテンツポリシーおよび各作品の著作権を尊重してください。
