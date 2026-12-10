FROM antioch-engine/base
RUN python -m pip install --no-cache-dir uv==0.11.0
ENV UV_PROJECT_ENVIRONMENT=/opt/pen-venv
WORKDIR /tmp/pen-build
COPY pyproject.toml uv.lock .python-version ./
RUN uv python install 3.13.12 && uv sync --python 3.13.12 --frozen --no-dev --no-install-project
ENV PATH="/opt/pen-venv/bin:${PATH}" \
    ANTIOCH_PROJECT_DIR=/workspace/project \
    MUJOCO_GL=disable \
    PYTHONUNBUFFERED=1
WORKDIR /workspace/project
