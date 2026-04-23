# MNIST Digit Recognizer

Simple CNN for Kaggle's Digit Recognizer competition.  
Gets ~99% accuracy in under 2 minutes on a laptop CPU.

## What I used

- PyTorch + torchvision
- Custom CNN: 2 conv layers, 2 fully connected, dropout
- 5 epochs (can go to 15 for better score)
- No fancy stuff – just works

## Files

- `train_mnist.py` – trains the model and creates `submission.csv`
- `submission.csv` – output to upload on Kaggle
- `test.csv` – download from Kaggle (not included)

## How to run

```bash
pip install torch torchvision pandas
python train_mnist.py
