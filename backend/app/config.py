from pydantic import BaseSettings


class Settings(BaseSettings):
    api_prefix: str = "/api"
    allowed_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "https://brain-stroke-2jgufiewt-siddarths-projects-4dbf7b6f.vercel.app",
    ]
    model_device: str = "cpu"

    class Config:
        env_file = ".env"


settings = Settings()
