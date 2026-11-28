# PAAM - Personal AI Asset Manager
A multi-agent system that tracks and consolidates your investments, provides real-time market insights, and keeps you informed - enabling seamless, efficient portfolio management.

## Prerequisites

- **Python 3.14** or higher
- Required dependencies listed in [requirements.txt](https://github.com/Msundarv/PAAM/blob/main/requirements.txt)

Install dependencies:
```bash
pip install -r requirements.txt
```

## Config

1. Create a `.env` file in the project root directory by copying `.env.example` and adding your required API keys and credentials.
2. Define your assets in `/data/my_assets.yml` following the schema provided in the example file `sample_assets.yml`.
3. App specific config like llm selection, base currency can be configured in `/config/app_config.yml`.

### Auth Setup

Create `.streamlit/secrets.toml` in the project root and fill in your chosen username and a strong, unique password. Git ignores this file.

```toml
[paam]
username = ""
password = ""
```

## Quick Start

To run the application locally:

```bash
python -m streamlit run paam.py
```

Enter your username and password and select **Sign in**. Use **Sign out** in the sidebar to end the current Streamlit session.

## Demo

[![PAAM Demo Video](http://img.youtube.com/vi/TfWo4lR8nIk/0.jpg)](http://www.youtube.com/watch?v=TfWo4lR8nIk "Watch PAAM Demo")

## Author

[Sundar V](http://msundarv.com/)
