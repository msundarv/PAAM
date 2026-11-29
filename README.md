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

1. Use [`.env.example`](.env.example) as the reference for API and tracing variables. Add the settings you use to `.streamlit/secrets.toml` as quoted TOML strings before `[paam]` and `[portfolio]`. 
2. Set your username and password under `[paam]` in `.streamlit/secrets.toml` using the [Auth Setup](#auth-setup) instructions below.
3. Configure your portfolio using the [portfolio setup](#portfolio-setup) below.
4. App specific config like llm selection, base currency can be configured in `/config/app_config.yml`.

### Auth Setup

Create `.streamlit/secrets.toml` in the project root and fill in your chosen username and a strong, unique password. Git ignores this file.

```toml
[paam]
username = ""
password = ""
```

### Portfolio Setup

PAAM loads `data/my_assets.yml` when it exists. Use `data/sample_assets.yml` as the schema reference. Alternatively, add a `[portfolio]` section to Streamlit Secrets and set `assets_yaml` to the full YAML contents. 

```toml
[portfolio]
assets_yaml = '''
# Paste the contents of data/my_assets.yml here.
'''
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
