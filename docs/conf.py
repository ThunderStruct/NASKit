# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
sys.path.insert(0, os.path.abspath('../'))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'NASKit'
copyright = '2023, NASKit Research Team'
author = 'NASKit Research Team'
release = '0.1.1'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.viewcode',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx_copybutton',
    'sphinx_design',
]

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# The docstrings use single backticks for code
default_role = 'code'

# Show `NASController` rather than its full path
add_module_names = False

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo'
html_title = 'NASKit'
html_favicon = '_static/naskit-icon.svg'
html_static_path = ['_static']
html_css_files = ['custom.css']

pygments_style = 'default'
pygments_dark_style = 'github-dark'

# Set by Read the Docs
html_baseurl = os.environ.get('READTHEDOCS_CANONICAL_URL', '')

# -- Extension configuration -------------------------------------------------

# Napoleon settings
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = False
napoleon_use_admonition_for_examples = False
napoleon_use_admonition_for_notes = False
napoleon_use_admonition_for_references = False
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = False
napoleon_type_aliases = None
napoleon_attr_annotations = True

# Autodoc settings
# The docs can be built without installing PyTorch and the other dependencies
autodoc_mock_imports = [
    'torch',
    'torchvision',
    'numpy',
    'matplotlib',
    'networkx',
    'scipy',
    'pandas',
    'PIL',
    'psutil',
    'nasbenchapi',
]
autodoc_class_signature = 'separated'
autodoc_default_options = {
    'members': True,
    'member-order': 'bysource',
    'special-members': '__init__',
    'undoc-members': True,
    'exclude-members': '__weakref__'
}

# Autosummary settings
autosummary_generate = True

# The master toctree document.
master_doc = 'index'

# HTML theme options
GITHUB_ICON = (
    '<svg stroke="currentColor" fill="currentColor" stroke-width='
    '"0" viewBox="0 0 16 16"><path fill-rule="evenodd" d="M8 0C3.'
    '58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.3'
    '8 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.'
    '48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.'
    '82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.6'
    '4-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.1'
    '2 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .2'
    '7 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 '
    '1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 '
    '0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 '
    '16 8c0-4.42-3.58-8-8-8z"></path></svg>'
)

html_theme_options = {
    'light_logo': 'naskit-logo-light.svg',
    'dark_logo': 'naskit-logo-on-dark.svg',
    'sidebar_hide_name': True,
    'navigation_with_keys': True,
    # "Edit this page" links
    'source_repository': 'https://github.com/ThunderStruct/NASKit/',
    'source_branch': 'main',
    'source_directory': 'docs/',
    'footer_icons': [
        {
            'name': 'GitHub',
            'url': 'https://github.com/ThunderStruct/NASKit',
            'html': GITHUB_ICON,
            'class': '',
        },
    ],
    # The logo's colors. The teal is darker in the light mode so that links are
    # easy to read
    'light_css_variables': {
        'color-brand-primary': '#0B7A6E',
        'color-brand-content': '#0B7A6E',
        'color-brand-visited': '#0B7A6E',
        'color-sidebar-background': '#F6F8FA',
        'color-sidebar-background-border': '#E4E9EE',
        'color-sidebar-item-background--hover': '#E6F4F2',
        'color-api-background': '#F3F8F8',
        'color-api-name': '#10263B',
        'color-api-pre-name': '#5B6B7A',
    },
    'dark_css_variables': {
        'color-brand-primary': '#2FC7B5',
        'color-brand-content': '#2FC7B5',
        'color-brand-visited': '#2FC7B5',
        'color-background-primary': '#0D1620',
        'color-background-secondary': '#111D29',
        'color-background-hover': '#1A2A39',
        'color-background-border': '#223446',
        'color-sidebar-background': '#0A121A',
        'color-sidebar-background-border': '#1B2A38',
        'color-sidebar-item-background--hover': '#14242F',
        'color-card-background': '#111D29',
        'color-card-border': '#223446',
        'color-api-background': '#13212E',
        'color-api-name': '#F3F6F9',
        'color-api-pre-name': '#9DB0C1',
    },
}
