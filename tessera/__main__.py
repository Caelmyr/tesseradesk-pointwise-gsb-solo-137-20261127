import os

from .server import create_app


if __name__ == '__main__':
    create_app().run(
        host=os.environ.get('BIND_ADDRESS', '127.0.0.1'),
        port=int(os.environ.get('PORT', 8080)),
        threaded=True,
    )
