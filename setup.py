from pathlib import Path
import shutil
import subprocess

from setuptools import setup
from setuptools.command.build_py import build_py


class CustomBuild(build_py):
    def run(self):
        project = Path(__file__).resolve().parent
        library_dir = project / "lib"
        subprocess.run(["bash", "compile.sh"], cwd=library_dir, check=True)
        super().run()
        for name in ("libcalcesp.so", "libdensity.so"):
            for directory in (project / "src", Path(self.build_lib)):
                shutil.copy2(library_dir / name, directory / "qcp_density_operations" / name)


setup(cmdclass={"build_py": CustomBuild})
