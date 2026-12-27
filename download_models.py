"""
预下载所有需要的 Hugging Face 模型到项目 models 目录
首次部署时运行一次即可
"""
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from huggingface_hub import snapshot_download

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')

MODELS = [
    # Docling 相关
    ('docling-project/docling-layout-heron', None),
    ('ds4sd/docling-models', 'v2.3.0'),
    # Chonkie 语义分块
    ('minishlab/potion-base-8M', None),
]

print(f"下载到目录: {CACHE_DIR}")
print("=" * 60)

for model_id, revision in MODELS:
    try:
        print(f"\n[下载中] {model_id} (revision={revision})")
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=CACHE_DIR
        )
        print(f"[成功] {model_id}")
    except Exception as e:
        print(f"[失败] {model_id}: {e}")

print("\n" + "=" * 60)
print("下载完成！")
