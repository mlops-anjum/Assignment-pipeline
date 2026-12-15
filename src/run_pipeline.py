import subprocess
import sys

def run_step(cmd):
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, check=True)
    return result.returncode

def main():
    run_step([sys.executable, "project/src/preprocess.py"])
    run_step([sys.executable, "project/src/train_mlflow.py"])
    print("Pipeline finished cleanly!")

if __name__ == "__main__":
    main()
