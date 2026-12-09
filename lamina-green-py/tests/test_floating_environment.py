"""Foreign caller controls remain unchanged across continuous Green operations."""
import ctypes
import platform
from pathlib import Path
import shutil
import subprocess
import numpy as np
import pytest
import lamina
import lamina_green as green

pytestmark = pytest.mark.skipif(platform.machine().lower() not in {'x86_64','amd64'}, reason='x86-64 native qualification')

@pytest.fixture(scope='module')
def controls(tmp_path_factory):
    library = tmp_path_factory.mktemp('green-fp')/'control.so'
    subprocess.run([shutil.which('cc'), '-shared', '-fPIC', '-O2', '-fno-fast-math', str(Path(__file__).with_name('fenv_control.c')), '-o', str(library)], check=True)
    dll = ctypes.CDLL(str(library))
    dll.fenv_get.restype = ctypes.c_uint32
    dll.fenv_set.argtypes = [ctypes.c_uint32]
    return dll

@pytest.mark.parametrize('mode',[0,0x8000,0x40,0x8040])
def test_profile_callback_and_radiation_restore(controls, mode):
    dll = controls
    z = np.array([0., .1e-6, .2e-6])
    vector = np.array([[0.,1.,0.]]*3, complex)
    coordinates = np.array([[1e6, .5e6]])
    stack = lamina.Stack(1., [(4., .3e-6)], 2.25)
    model = green.RadiationStack(stack, 1.55e-6, reference_planes_m=(-.1e-6, .4e-6))
    basis = green.SourceBasis([green.SourceProfile(z, vector)])
    expected = model.evaluate(coordinates, basis)
    original = dll.fenv_get()
    def callback(points, side):
        assert dll.fenv_get() & 0xFFC0 == 0x1F80
        dll.fenv_set(0x9FC0)
        return vector
    try:
        saved = 0x1FA1 | mode
        dll.fenv_set(saved)
        assert getattr(green._native.NativeSourceBasis, '_lamina_ieee_boundary', False)
        raw = green._native.NativeSourceBasis([z.astype('<f8').tobytes()], [vector.astype('<c16').tobytes()])
        assert dll.fenv_get() == saved
        assert type(raw) is type(basis._native)
        profile = green.VerticalProfile(green.ProfileKind.ELECTRIC_FIELD, callback)
        assert dll.fenv_get() == saved
        values = profile.evaluate(z)
        assert dll.fenv_get() == saved
        assert values.tobytes() == vector.tobytes()
        batch = model.evaluate(coordinates, basis)
        assert dll.fenv_get() == saved
        assert batch.T_ohm_m.tobytes() == expected.T_ohm_m.tobytes()
        assert batch.W_per_ohm.tobytes() == expected.W_per_ohm.tobytes()
        with pytest.raises(ValueError):
            green.SourceProfile([0.,0.], [[0.,1.,0.]]*2)
        assert dll.fenv_get() == saved
    finally:
        dll.fenv_set(original)
