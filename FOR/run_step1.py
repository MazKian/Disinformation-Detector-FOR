import time
from collections import Counter

from pipeline import config
from pipeline.data_loader import load_posts
from pipeline.preprocess import preprocess_for_ocr, read_image, save_image


def main():
    posts = load_posts()
    print(f"Loaded {len(posts)} posts")
    print("Label counts:", dict(Counter(p.label for p in posts)))
    print()

    for post in posts:
        start = time.perf_counter()
        original = read_image(post.image_path)
        h, w = original.shape[:2]

        versions = preprocess_for_ocr(original)
        for name, img in versions.items():
            save_image(config.PREPROCESSED_DIR / f"{post.post_id}_{name}.png", img)

        elapsed = time.perf_counter() - start
        print(f"[OK] {post.post_id}  original {w}x{h}  ->  {versions['gray'].shape[1]}x{versions['gray'].shape[0]}  ({elapsed:.2f}s)")
        print(f"     caption: {post.caption[:70]}{'...' if len(post.caption) > 70 else ''}")

    print(f"\nPreprocessed images saved to: {config.PREPROCESSED_DIR}")


if __name__ == "__main__":
    main()