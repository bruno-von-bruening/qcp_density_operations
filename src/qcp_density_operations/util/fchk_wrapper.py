
from qcp_objects.operations.hack_fchk_file import process_mp2_and_cc_file
from qcp_global_utils.environment.file_handling import pdtc_file
from pydantic import BaseModel
import os, shutil
class hacked_fchk_file(BaseModel):
    original:pdtc_file
    hacked_file:pdtc_file
    def __init__(self, inp):
        tmp_inp=process_mp2_and_cc_file(inp)
        super().__init__(
            original=inp,
            hacked_file=tmp_inp,
        )
    def clean(self):
        assert os.path.basename(self.hacked_file).startswith('tmp.')
        os.remove(self.hacked_file)