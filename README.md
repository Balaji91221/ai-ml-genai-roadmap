<div align="center">

# AI, ML & Generative AI Learning Roadmap

**A structured path from Python and mathematics to machine learning, language models, and agent systems.**

Created by **Kelavath Balaji Naik** · AI/ML Engineer

[Start learning](#learning-path) · [Notebooks](#run-the-notebooks) · [Website](#run-the-learning-website) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)

</div>

## Why this repository exists

Learning AI involves more than collecting model APIs. This repository connects mathematical foundations, small experiments, and application-oriented topics so learners can understand why a technique works and where it belongs in a larger system.

Use the module guides for context, then work through the associated notebooks. The collection includes both executable examples and written study material; coverage varies by module.

## Learning path

```mermaid
flowchart LR
  Foundations[Python and mathematics] --> ML[Classical machine learning]
  ML --> DL[Neural networks and vision]
  DL --> NLP[Language and attention]
  NLP --> GenAI[LLMs, RAG, and agents]
  GenAI --> Operations[Evaluation and MLOps topics]
```

| Stage | Start here | Topics in the repository |
|---|---|---|
| Foundations | [Python essentials](01-foundations/01-python-essentials/README.md) | Python, NumPy, Pandas, and visualization |
| Mathematics | [Mathematics for AI](01-foundations/02-mathematics-for-ai/README.md) | Linear algebra, probability, calculus, and optimization |
| Machine learning | [ML fundamentals](02-machine-learning/01-ml-fundamentals/README.md) | Regression, classification, clustering, PCA, and evaluation |
| Deep learning | [Neural network basics](03-deep-learning/01-neural-network-basics/README.md) | Networks, CNNs, recurrent models, and attention notebooks |
| NLP | [Text processing](04-nlp/01-text-processing/README.md) | Text preparation, embeddings, language models, and attention |
| Generative AI | [Generative AI guide](05-generative-ai/README.md) | Transformers, prompting, fine-tuning, RAG, and agents |
| Operations | [MLOps introduction](06-advanced/01-mlops/README.md) | Deployment and model-operation study material |

### Practical starting points

- [House-price project guide](projects/beginner/02-house-price-prediction/README.md): connect tabular data and regression.
- [RAG chatbot guide](projects/advanced/01-rag-chatbot/README.md): explore retrieval-backed responses.
- [Project index](projects/README.md): browse application exercises.
- [Python and ML cheatsheet](resources/cheatsheets/python-ml-cheatsheet.md) and [LLM prompting cheatsheet](resources/cheatsheets/llm-prompting-cheatsheet.md): quick references while experimenting.

## Run the notebooks

Download and extract the repository. Create an isolated Python environment and read [SETUP.md](SETUP.md) for the broader environment guide.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

On Windows, activate with `.venv\Scriptsctivate`. The dependency list spans several frameworks and is not a reproducible lockfile; use versions supported by your Python installation and hardware. For one topic, you can instead create a focused environment with that notebook's imports.

Start with `01-foundations/01-python-essentials/notebooks/01_python_basics.ipynb`. Read each notebook before executing it: dataset downloads, GPU requirements, and provider access differ across examples. Keep API credentials outside committed cells and outputs.

## Run the learning website

The optional `website/` application uses Next.js, React, TypeScript, and Tailwind CSS.

```bash
cd website
npm install
npm run dev
```

Open the local address printed by Next.js. The declared scripts also include `npm run build`, `npm start`, and `npm run lint`.

## Repository architecture

```mermaid
flowchart TB
  Guides[Module README guides] --> Study[Topic study]
  Notebooks[Python notebooks] --> Experiments[Interactive experiments]
  Resources[Cheatsheets and reading lists] --> Study
  Website[Next.js app routes] --> Catalog[Module, project, and notebook views]
```

`01-foundations/` through `06-advanced/` organize the curriculum. `projects/` contains exercise guides, `resources/` contains supporting references, and `website/` provides a separate browsing interface.

## How to study and contribute

For each topic, explain the idea in your own words, execute a small example, change one assumption, and record the effect. For models, keep training and evaluation data separate and report the experiment settings alongside any metric.

Contributions should identify the prerequisite knowledge, required packages, data source, expected learning outcome, and limits of the example. See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and [the reading list](resources/reading-list/README.md) for further study.

## License

This repository is released under the [MIT license](LICENSE). External datasets, model weights, and linked resources retain their own terms.
