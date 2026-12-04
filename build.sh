#!/bin/bash
python scripts/package.py build 2>&1 | grep -v 'Not found:' && git restore ai_diffusion/language/
