import argparse
import os
import uvicorn
from .config import setting, positive_int

def main(argv=None):
    parser = argparse.ArgumentParser(description='Grid Maker web server')
    parser.add_argument('--reload', dest='reload', action='store_true', default=False,
                        help='enable uvicorn auto-reload (default: off)')
    parser.add_argument('--no-reload', dest='reload', action='store_false',
                        help='disable uvicorn auto-reload (default)')
    args = parser.parse_args(argv)

    os.environ.setdefault("OCR_OPENCV_THREADS", "4")
    uvicorn.run('App.web_server:app', host=setting('OCR_WEB_HOST', '127.0.0.1'),
                port=positive_int('OCR_WEB_PORT', 8019), log_level=setting('LOG_LEVEL', 'info').lower(),
                access_log=False, reload=args.reload,)


if __name__ == '__main__':
    main()
