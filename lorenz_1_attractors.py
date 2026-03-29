#!/usr/bin/env python
# coding: utf-8

# # Lorenz Attractors
# 
# The Lorenz attractors are a set of 3 coupled differential equations that, while simple in form, lead to highly nonlinear behavior. These are interesting because, although solutions to these differential equations exhibit divergent behavior and nonlinear effects, they also appear to follow a "global" pattern.
# 
# The differential equations are written in terms of three dependent variables ($x$, $y$, $z$) and one independent variable ($t$), as well as three parameters: $\sigma$, $r$, and $b$, with each parameter appearing once in a single differential equation.
# 
# $$
# \dfrac{dx}{dt} = \sigma (y-x) \\
# \dfrac{dy}{dt} = rx - y - xz \\
# \dfrac{dz}{dt} = xy - bz 
# $$
# 
# These equations originally came from numerical experiments run by Edward Lorenz, a meterologist studying the Earth's atmosphere. The equations can be interpreted in that domain as $x$ being the rate of convective overturning, while $y$ and $z$ are the horiziontal and vertical temperature variations in the atmosphere.
# 
# Earth's atmosphere is modeled using $\sigma = 10, b = \frac{8}{3}$. The third parameter $r$ controls the nonlinear dynamical behavior.

# In[3]:


get_ipython().run_line_magic('load_ext', 'base16_mplrc')
get_ipython().run_line_magic('base16_mplrc', 'dark bespin')


# In[4]:


import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import seaborn as sns


# In[5]:


get_ipython().run_line_magic('matplotlib', 'inline')


# In[6]:


def lorenz(in_, t, sigma, b, r):
    """Evaluates the RHS of the 3 
    Lorenz attractor differential equations.

    in_ : initial vector of [x_0, y_0, z_0]
    t : time vector (not used, but present for odeint() call)
    sigma : numerical parameter 1
    b :     numerical parameter 2
    r :     numerical parameter 3
    """
    x = in_[0]
    y = in_[1]
    z = in_[2]
    return [sigma*(y-x),
            r*x - y - x*z,
            x*y - b*z]


# In[7]:


def get_lorenz_solution(in_0, tmax, nt, args_tuple):
    t = np.linspace(0, tmax, nt)
    soln = odeint(lorenz, in_0, t, args=args_tuple).T
    return t, soln


# In[8]:


in_0 = [5.0, 5.0, 5.0]
t_max = 20
t_steps = 20000
t, [solx, soly, solz] = get_lorenz_solution(in_0, t_max, t_steps, 
                                            (10.0, 8/3, 28))


# In[9]:


fig, ax = plt.subplots(1,1, figsize=(8,8))
ax.plot(t, solx, label='x')
ax.plot(t, soly, label='y')
ax.plot(t, solz, label='z')
ax.legend()
plt.show()


# In[ ]:




