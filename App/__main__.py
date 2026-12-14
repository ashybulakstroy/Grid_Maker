import os
import uvicorn
from .config import setting, positive_int

def main():
    os.environ.setdefault("OCR_OPENCV_THREADS", "4")
    uvicorn.run('App.web_server:app', host=setting('OCR_WEB_HOST', '127.0.0.1'),
                port=positive_int('OCR_WEB_PORT', 8019), log_level=setting('LOG_LEVEL', 'info').lower(),
                access_log=False)


if __name__ == '__main__':
    main()
