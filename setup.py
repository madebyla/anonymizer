#!/usr/bin/env python

from distutils.core import setup
from setuptools import find_packages

setup(name='uai-anonymizer',
      version='latest',
      packages=find_packages(exclude=['test', 'test.*']),

      install_requires=[
          'numpy>=2.2.5',
          'tensorflow>=2.20.0',
          'scipy>=1.16.0',
          'Pillow>=11.3.0',
          'requests>=2.32.5',
          'tqdm>=4.67.1',
      ],

      dependency_links=[
      ],
      )
