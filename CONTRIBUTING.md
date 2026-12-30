# Contributing to Employee Attrition Predictor

Thank you for your interest in contributing! We welcome bug reports, documentation improvements, model enhancements, and new tests.

## Development Setup

```bash
git clone https://github.com/MeetMevada07/employee-attrition-predictor.git
cd employee-attrition-predictor
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

## Coding Standards

- Format and lint with `ruff check .` and `ruff format --check .`
- Type-check `src/` with `mypy src`
- Write unit and integration tests in `tests/` and verify with `pytest`
- Avoid data leakage: all preprocessing and resampling must run inside scikit-learn/imblearn `Pipeline` objects fit strictly on training folds.

## Pull Request Process

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Ensure all CI checks (`ruff`, `mypy`, `pytest`) pass locally.
3. Update `README.md`, `docs/`, or `CHANGELOG.md` if behavior or metrics change.
4. Submit a clear Pull Request using the repository PR template.
