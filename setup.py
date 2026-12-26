"""Optional buffer-protocol counting accelerator; compiler failures keep NumPy usable."""

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            'phy.apps.large_recording._correlograms',
            ['phy/apps/large_recording/_correlograms.c'],
            optional=True,
        )
    ]
)
