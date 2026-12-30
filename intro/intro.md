---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.18.0-dev
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

# Python scientific computing ecosystem

**Authors**: _Fernando Perez, Emmanuelle Gouillart, Gaël Varoquaux,
Valentin Haenel_

## Why Python?

### The scientist's needs

- Get data (simulation, experiment control),
- Manipulate and process data,
- Visualize results, quickly to understand, but also with high quality
  figures, for reports or publications.

### Python's strengths

- **Batteries included** Rich collection of already existing **bricks**
  of classic numerical methods, plotting or data processing tools. We
  don't want to re-program the plotting of a curve, a Fourier transform
  or a fitting algorithm. Don't reinvent the wheel!
- **Easy to learn** Most scientists are not paid as programmers, neither
  have they been trained so. They need to be able to draw a curve, smooth
  a signal, do a Fourier transform in a few minutes.
- **Easy communication** To keep code alive within a lab or a company
  it should be as readable as a book by collaborators, students, or
  maybe customers. Python syntax is simple, avoiding strange symbols or
  lengthy routine specifications that would divert the reader from
  mathematical or scientific understanding of the code.
- **Efficient code** Python numerical modules are computationally
  efficient. But needless to say that a very fast code becomes useless if
  too much time is spent writing it. Python aims for quick development
  times and quick execution times.
- **Universal** Python is a language used for many different problems.
  Learning Python avoids learning a new software for each new problem.

### How does Python compare to other solutions?

::: {list-table} **Compiled languages (C, C++, Fortran, Rust, ...)**

- - Pros
  - Very fast. For heavy numerical computations, it is difficult to outperform
    compiled code.
- - Cons
  - Higher friction for exploratory work: mandatory compilation steps, less
    interactive development, more verbose syntax, and manual memory management
    in C, C++, and Fortran. These languages have a steeper learning curve for
    non-programmers.

:::

::: {list-table} **MATLAB scripting language**

- - Pros
  - - Very rich collection of domain-specific toolboxes with mature algorithms.
      Fast execution because core routines are implemented in compiled code.
    - Integrated development environment with comprehensive built-in
      documentation and help.
    - Commercial support is available.
- - Cons
  - - General-purpose programming features are more limited than in modern
      general-purpose languages.
    - Proprietary and paid, which can complicate sharing, reproducibility, and
      deployment on shared clusters or cloud resources.

:::

::: {list-table} **Julia**

- - Pros
  - - Designed for scientific computing: interactive, readable syntax with
      just-in-time (JIT) compiled execution speed close to C and Fortran.
    - Built-in package manager and strong interoperability with Python, C, and
      Fortran.
- - Cons
  - - Smaller general-purpose ecosystem and community than Python outside
      numerical and technical computing.
    - Just-in-time compilation can introduce startup latency ("time to first
      plot"), though precompilation has reduced this in recent releases.

:::

::: {list-table} **Other scripting languages:** R, Octave, Scilab, IDL, etc.

- - Pros
  - - Open-source and free (R, Octave, Scilab), or specialized for particular
      domains.
    - Very strong ecosystems in specific areas (for example, statistical
      modeling and bioinformatics in R).
- - Cons
  - - Often narrower general-purpose ecosystems outside their primary domain
      (for example, statistical computing for R or plotting for gnuplot).

:::

::: {list-table} **Python**

- - Pros
  - - Very rich scientific computing ecosystem (NumPy, SciPy, Matplotlib,
      pandas, scikit-learn, and many domain libraries).
    - Readable, general-purpose language well suited to both exploratory
      analysis and maintainable software: we “code what we think”.
    - Broad library ecosystem beyond scientific computing (data engineering,
      web APIs, machine learning, hardware control, automation).
    - Free and open-source software, widely adopted, with a large scientific
      community.
    - Wide choice of interactive environments and editors, including IPython,
      JupyterLab, Spyder, PyCharm, and Visual Studio Code.
- - Cons
  - - Pure Python loops are much slower than compiled code, so
      performance-critical kernels rely on vectorized array operations or
      compiled extensions (C, C++, Fortran, Cython, Rust, or Numba).
    - Some highly specialized algorithms or commercial toolboxes remain more
      established in domain-specific software.

:::

+++

### The scientific Python ecosystem

Unlike MATLAB or R, Python does not come with a pre-bundled set
of modules for scientific computing. Below are the basic building blocks
that can be combined to obtain a scientific computing environment:

**Python**, a generic and modern computing language

- The language: flow control, data types (`string`, `int`),
  data collections (lists, dictionaries), etc.
- Modules of the standard library: string processing, file
  management, simple network protocols.
- A large number of specialized modules or applications written in
  Python: web framework, etc. ... and scientific
  computing.
- Development tools (automatic testing, documentation generation)

:::{admonition} See also

[Chapter on Python language](python-language-chapter)
:::

**Core numeric libraries**

- **NumPy**: numerical computing with powerful **numerical arrays**
  objects, and routines to manipulate them. <https://numpy.org/>

  :::{seealso}
  {ref}`Chapter on Numpy <numpy>`
  :::

- **SciPy** : high-level numerical routines.
  Optimization, regression, interpolation, etc <https://scipy.org/>

  :::{seealso}
  {ref}`Chapter on SciPy <scipy>`
  :::

- **Matplotlib** : 2-D visualization, "publication-ready" plots
  <https://matplotlib.org/>

  :::{seealso}
  {ref}`Chapter on Matplotlib <matplotlib>`
  :::

**Advanced interactive environments**:

- **IPython**, an advanced **Python console** <https://ipython.org/>
- **Jupyter**, **notebooks** in the browser <https://jupyter.org/>

**Domain-specific packages**,

- **pandas, statsmodels, seaborn** for {ref}`statistics <statistics>`
- **sympy** for {ref}`symbolic computing <sympy>`
- **scikit-image** for {ref}`image processing <scikit-image>`
- **scikit-learn** for {ref}`machine learning <scikit-learn-chapter>`

and many more packages not documented in the Scientific Python Lectures.

:::{admonition} See also

- [Chapters on advanced topics](advanced-topics-part)
- [Chapters on packages and applications](applications-part)
  :::

{{ clear_floats }}

```{code-cell}
:tags: [hide-input]

import numpy as np
```

(installing-working-environment)=

## Before starting: Installing a working environment

To follow these lectures cleanly without interfering with your operating
system's Python installation, we recommend creating an isolated **virtual
environment** and installing the scientific Python packages inside it.

### Quickstart with `venv` and `pip`

1. Install Python 3 from [python.org](https://www.python.org/downloads/) (or
   your operating system's package manager).
2. Create and activate a dedicated virtual environment using Python's built-in
   [`venv`](https://docs.python.org/3/library/venv.html) module:

   ```bash
   python -m venv spl-env

   # Activate on Linux / macOS:
   source spl-env/bin/activate

   # Activate on Windows (PowerShell):
   spl-env\Scripts\Activate.ps1
   ```

3. Install the core packages used in the introductory chapters:

   ```bash
   python -m pip install ipython jupyterlab numpy scipy matplotlib
   ```

   To run the examples across all chapters (including pandas, scikit-learn,
   scikit-image, sympy, statsmodels, and seaborn), download the lecture
   {download}`requirements.txt <../requirements.txt>` file and run:

   ```bash
   python -m pip install -r requirements.txt
   ```

::: {note}
:class: dropdown

If you prefer a single fast tool that manages both Python versions and virtual
environments, [`uv`](https://docs.astral.sh/uv/) is a widely adopted
alternative to `venv` and `pip`:

```bash
uv venv
uv pip install ipython jupyterlab numpy scipy matplotlib
```

:::

### Alternative: Conda-based environments (`miniforge` or `pixi`)

If your work also depends on compiled non-Python libraries (for example, GDAL,
HDF5, or Fortran/C toolchains), community-maintained `conda-forge` tools such
as [Miniforge](https://conda-forge.org/download/) or
[Pixi](https://pixi.prefix.dev/) manage Python and system libraries together:

```bash
conda create -n spl-env python ipython jupyterlab numpy scipy matplotlib
conda activate spl-env
```

:::{admonition} See also

- [Scientific Python Development Environment guide](https://learn.scientific-python.org/development/tutorials/dev-environment/)
  for detailed setup instructions across macOS, Linux, and Windows.
- [Installing Jupyter](https://jupyter.org/install) for working with
  JupyterLab and Jupyter Notebook.
  :::

+++

## The workflow: interactive environments and text editors

**Interactive work to test and understand algorithms:** In this section, we
describe a workflow combining interactive work and consolidation.

Python is a general-purpose language. As such, there is not one blessed
environment to work in, and not only one way of using it. Although
this makes it harder for beginners to find their way, it makes it
possible for Python to be used for programs, in web servers, or
embedded devices.

(interactive-work)=

### Interactive work

We recommend an interactive work with the [IPython](https://ipython.org) console, or its offspring, the [Jupyter notebook](https://docs.jupyter.org/en/latest/content-quickstart.html). They
are handy to explore and understand algorithms.

:::{sidebar} Under the notebook
To execute code, press "shift enter"
:::

Start `ipython`:

```ipython
In [2]: print('Hello world')
Hello world
```

Getting help by using the **?** operator after an object:

```ipython
In [3]: print?
Signature: print(*args, sep=' ', end='\n', file=None, flush=False)
Docstring:
Prints the values to a stream, or to sys.stdout by default.

sep
  string inserted between values, default a space.
end
  string appended after the last value, default a newline.
file
  a file-like object (stream); defaults to the current sys.stdout.
flush
  whether to forcibly flush the stream.
Type:      builtin_function_or_method
```

:::{admonition} See also

- IPython user manual: <https://ipython.readthedocs.io/en/stable/>
- Jupyter Notebook QuickStart:
  <https://docs.jupyter.org/en/latest/start/index.html>
  :::

### Elaboration of the work in an editor

As you move forward, it will be important to not only work interactively,
but also to create and reuse Python files. For this, a powerful code editor
will get you far. Here are several good easy-to-use editors:

- [Spyder](https://www.spyder-ide.org/): integrates an IPython
  console, a debugger, a profiler...
- [PyCharm](https://www.jetbrains.com/pycharm): integrates an IPython
  console, notebooks, a debugger... (freely available,
  but commercial)
- [Visual Studio Code](https://code.visualstudio.com/docs/languages/python):
  integrates a Python console, notebooks, a debugger, ...

You can install any of these editors separately and configure them to use the
virtual environment you created above.

As an exercise, create a file `my_file.py` in a code editor, and add the
following lines:

```python
s = 'Hello world'
print(s)
```

Now, you can run it in IPython console or a notebook and explore the
resulting variables:

```ipython
In [1]: %run my_file.py
Hello world

In [2]: %whos
Variable   Type    Data/Info
----------------------------
s          str     Hello world
```

:::{admonition} From a script to functions
While it is tempting to work only with scripts, that is a file full
of instructions following each other, do plan to progressively evolve
the script to a set of functions:

- A script is not reusable, functions are.
- Thinking in terms of functions helps breaking the problem in small
  blocks.
  :::

### IPython and Jupyter Tips and Tricks

The user manuals contain a wealth of information. Here we give a quick
introduction to four useful features: _history_, _tab completion_, _magic
functions_, and _aliases_.

#### Command history

Like a UNIX shell, the IPython console supports command history. Type the _up_
and _down_ cursor keys to navigate previously typed commands:

```ipython
In [3]: x = 10

In [4]: <UP>

In [4]: x = 10
```

#### Tab completion

Tab completion is a convenient way to explore the structure of any object
you’re dealing with. Simply type `object_name.`\<TAB> to view the object’s
attributes. Besides Python objects and keywords, tab completion also works on
file and directory names.\*

```ipython
In [5]: x = 10

In [6]: x.<TAB>
          as_integer_ratio() conjugate()        imag               to_bytes()
          bit_count()        denominator        numerator
          bit_length()       from_bytes()       real
```

#### Magic functions

The console and the notebooks support so-called _magic_ functions by prefixing
a command with the `%` character. For example, the `run` and `whos` functions
from the previous section are magic functions. Note that, the setting
`automagic`, which is enabled by default, allows you to omit the preceding `%`
sign. Thus, you can just type the magic function and it will work.

Other useful magic functions are:

**`%cd` to change the current directory**

```ipython
In [1]: cd /tmp
/tmp
```

**`%cpaste`** allows you to paste code, especially code from websites which has
been prefixed with the standard Python prompt (e.g. `>>>`) or with an ipython
prompt, (e.g. `in [3]`):

```ipython
In [2]: %cpaste
Pasting code; enter '--' alone on the line to stop or use Ctrl-D.
:>>> for i in range(3):
:...     print(i)
:--
0
1
2
```

**`%timeit`** allows you to time the execution of short snippets using the
`timeit` module from the standard library:

```ipython
In [3]: %timeit x = 10
10000000 loops, best of 3: 39 ns per loop
```

:::{seealso}
{ref}`Chapter on optimizing code <optimizing-code-chapter>`
:::

**`%debug`** allows you to enter post-mortem debugging. That is to say, if the
code you try to execute, raises an exception, using `%debug` will enter the
debugger at the point where the exception was thrown. For example, consider the following code.

```{code-cell}
def func(a, b):
    c = a * 3
    d = b * 20
    return c / d

func(2, 3)
```

All good, but now you try:

```{code-cell}
:tags: [raises-exception]

func(3, 0)
```

You run the code and see the error, but perhaps you want to go in and have
a look at what the values of `c` and `d` are at the time of the error.

You can next type the `%debug` magic to enter the debugger, where you can print out values inside the function, before exiting the debugger with `q` followed by Return.

```ipython
In [4]: %debug
> /var/folders/hd/rfxyn9gx4bl39bvwzrgn3rtr0000gn/T/ipykernel_62633/2015602957.py(2)func()
      1 def func(a, b):
----> 2     return a / b
      3
      4 func(10, 0)

ipdb>
```

(where `ipdb` is the debugger prompt).

:::{seealso}
{ref}`Chapter on debugging <debugging-chapter>`
:::

#### Aliases

IPython and Jupyter ship with various _aliases_ which emulate common UNIX
command line tools such as `ls` to list files, `cp` to copy files and `rm` to
remove files (a full list of aliases is shown when typing `alias`).

:::{admonition} Getting help

- The built-in cheat-sheet is accessible via the `%quickref` magic
  function.
- A list of all available magic functions is shown when typing `%magic`.
  :::
