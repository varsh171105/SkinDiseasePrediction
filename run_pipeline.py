"""Run the whole workflow: python run_pipeline.py [--skip-image]"""
import argparse

from src import data_validation, fusion, recommendation, report, train_image

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-image", action="store_true",
                    help="reuse the saved image feature vector instead of retraining EfficientNet-B0")
    args = ap.parse_args()
    if args.skip_image:
        df = data_validation.load_clean()
    else:
        df = data_validation.run()
        train_image.run()
    fusion.run()
    recommendation.build_specialist_practice(df[df["fold"] >= 0])
    report.run()
    print("Done. Metrics: outputs/metrics.json  Figures: docs/figures  App: streamlit run app.py")
