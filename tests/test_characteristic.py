import cmath
import math
import unittest
from heston import HestonParameters
from characteristic import heston_characteristic as cf, integrated_variance


def ode_reference(u,p,t,spot=100.,rate=.05,dividend=0.,steps=5000):
    # Independent RK4 integration of the affine Riccati ODEs.
    dt=t/steps
    c=d=0j
    def f(d):
        return .5*p.xi**2*d*d+(p.rho*p.xi*1j*u-p.kappa)*d-.5*(u*u+1j*u)
    for _ in range(steps):
        k1=f(d); k2=f(d+dt*k1/2); k3=f(d+dt*k2/2); k4=f(d+dt*k3)
        c += p.kappa*p.theta*dt*(d+2*(d+dt*k1/2)+2*(d+dt*k2/2)+(d+dt*k3))/6
        d += dt*(k1+2*k2+2*k3+k4)/6
    return cmath.exp(1j*u*(math.log(spot)+(rate-dividend)*t)+c+d*p.v0)


class CharacteristicTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(cf(0,HestonParameters()),1+0j)

    def test_expiry(self):
        self.assertAlmostEqual(cf(2.3,HestonParameters(),maturity=0),cmath.exp(2.3j*math.log(100)))

    def test_first_moment(self):
        for rho in (-1.,0.,1.):
            self.assertAlmostEqual(cf(-1j,HestonParameters(rho=rho,xi=2.),rate=-.01,dividend=.03),100*math.exp(-.04))

    def test_symmetry(self):
        for u in (.01,1.,20.,100.):
            p=HestonParameters()
            self.assertAlmostEqual(cf(-u,p),cf(u,p).conjugate())
            self.assertLessEqual(abs(cf(u,p)),1+1e-12)

    def test_integral(self):
        p=HestonParameters(v0=.09)
        self.assertAlmostEqual(integrated_variance(p,2),.08+.05*(1-math.exp(-4))/2)
        self.assertEqual(integrated_variance(p,0),0)

    def test_short_integral(self):
        p=HestonParameters(v0=0)
        self.assertAlmostEqual(integrated_variance(p,1e-10)/1e-20,p.theta*p.kappa/2,places=10)

    def test_constant_variance(self):
        p=HestonParameters(xi=0)
        for u in (1.,3.,2.-.5j):
            self.assertAlmostEqual(cf(u,p),cmath.exp(1j*u*(math.log(100)+.03)-.02*u*u))

    def test_deterministic_variance(self):
        p=HestonParameters(v0=.09,xi=0)
        u=2.-1j; t=2.
        expected=cmath.exp(1j*u*(math.log(100)+.05*t)-.5*(u*u+1j*u)*integrated_variance(p,t))
        self.assertAlmostEqual(cf(u,p,maturity=t),expected)

    def test_small_xi_limit(self):
        a=HestonParameters(v0=.09,xi=1e-9)
        b=HestonParameters(v0=.09,xi=0)
        self.assertLess(abs(cf(3-.5j,a)-cf(3-.5j,b)),1e-7)

    def test_log_mean(self):
        p=HestonParameters(v0=.09)
        u=1e-5
        estimated=cmath.log(cf(u,p)).imag/u
        self.assertAlmostEqual(estimated,math.log(100)+.05-.5*integrated_variance(p,1),places=8)

    def test_riccati_reference(self):
        for p in (HestonParameters(),HestonParameters(v0=0.,xi=.8,rho=.6,kappa=.4),HestonParameters(rho=1.,xi=.7,kappa=.2)):
            for u in (.2,2.,5.-.5j,2.-1j):
                with self.subTest(p=p,u=u):
                    self.assertLess(abs(cf(u,p,maturity=2)-ode_reference(u,p,2)),2e-8)

    def test_invalid(self):
        for kw in ({'spot':0},{'maturity':-1},{'rate':float('nan')},{'dividend':-1},{'spot':True}):
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                cf(1,HestonParameters(),**kw)
        for u in (True,float('inf'),1+1j,1-2j,'1'):
            with self.subTest(u=u),self.assertRaises(ValueError): cf(u,HestonParameters())
        with self.assertRaises(ValueError): cf(1,None)
