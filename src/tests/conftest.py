from hypothesis import settings
from hypothesis.configuration import set_hypothesis_home_dir
from hypothesis.database import DirectoryBasedExampleDatabase

from racing.helpers.config import ROOT

set_hypothesis_home_dir(ROOT / "build/python/hypothesis")
settings.register_profile("repo", database=DirectoryBasedExampleDatabase(ROOT / "build/python/hypothesis"))
settings.load_profile("repo")
