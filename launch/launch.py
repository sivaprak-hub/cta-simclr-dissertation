import sys
import os

dissertation_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, dissertation_dir)

os.environ.setdefault("QT_LOGGING_RULES", "*.debug=false;qt.qpa.*=false")

from code.widget import main

if __name__ == '__main__':
    main()
