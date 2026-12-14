# 🧠 Perfect Recall Quotient (PRQ) Benchmark

PRQ Benchmark is a benchmark designed to measure the perfect recall capabilities of large language models. Unlike traditional benchmarks, PRQ focuses specifically on a model's ability to retrieve exact information from previously read scientific papers, providing a quantitative measure of an AI's memory and recall precision.

Each question gives the model an exact quote from a highly cited scientific paper (`data.json`) and asks for the paper's title. An answer counts only if the title matches exactly.

## 📊 Benchmark Results

Results from August 2024:

<div align="center">

| Model                   | Percentage Success (%) |
|:-----------------------:|:------------------:|
| llama-3.1-70b-instruct  | 11.11              |
| claude-3.5-sonnet       | 5.56               |
| gpt-3.5-turbo           | 5.56               |
| llama-3.1-405b-instruct | 5.56               |
| mistral-large           | 5.56               |
| gemini-pro-1.5          | 0                  |
| claude-3-opus           | 0                  |
| gpt-4-turbo             | 0                  |
| gpt-4o                  | 0                  |
| gpt-4o-mini             | 0                  |
| llama-3.1-8b-instruct   | 0                  |

</div>

## 🚀 Getting Started

### 📋 Prerequisites

- Python 3.9+
- An [OpenRouter](https://openrouter.ai/) API key

### 💻 Installation

1. Clone the repository:
   ```
   git clone https://github.com/mrconter1/perfect-recall-quotient-benchmark
   cd perfect-recall-quotient-benchmark
   ```

2. Install required packages:
   ```
   pip install openai aiolimiter tabulate tqdm
   ```

### 🖥️ Usage

Run the main script:

```
export OPENROUTER_API_KEY='your-openrouter-api-key'
python main.py
```

The models and the number of attempts per question are set in `main.py`.

## 👥 Contributing

Contributions are welcome! Please fork the project, create a feature branch, and open a pull request.

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

## 📧 Contact

Rasmus Lindahl - rasmus.lindahl1996@gmail.com