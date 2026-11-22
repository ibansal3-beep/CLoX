
import sys
import numpy

if not hasattr(numpy, "_core"):
    sys.modules["numpy._core"] = numpy.core
    sys.modules["numpy._core.multiarray"] = numpy.core.multiarray
    sys.modules["numpy._core.numeric"] = numpy.core.numeric
    sys.modules["numpy._core.umath"] = numpy.core.umath
