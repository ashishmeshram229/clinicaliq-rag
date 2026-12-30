import uvicorn
from src.config import get_config
from src.api.server import app

if __name__ == "__main__":
    config = get_config()
    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=config.port,
        reload=False,
        log_level=config.log_level.lower(),
    )
