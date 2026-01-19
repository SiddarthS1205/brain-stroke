from pydantic import BaseSettings


class Settings(BaseSettings):
    api_prefix: str = "/api"
    allowed_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ]
    model_device: str = "cpu"

    class Config:
        env_file = ".env"


settings = Settings()
