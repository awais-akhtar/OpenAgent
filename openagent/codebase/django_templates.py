"""Django source templates for CodeQ-generated projects."""

import re

from .project_templates import DJANGO_SITE_JS


class DjangoTemplates:
    @staticmethod
    def _django_views(pages: list[tuple[str, str]]) -> str:
        functions = "\n\n".join(
            f"def {slug}(request):\n    return render(request, '{slug}.html')"
            for slug, _label in pages
        )
        return f"from django.shortcuts import render\n\n\n{functions}\n"

    @staticmethod
    def _django_urls(pages: list[tuple[str, str]]) -> str:
        routes = []
        for slug, _label in pages:
            route = "" if slug == "home" else f"{slug}/"
            routes.append(f"    path('{route}', views.{slug}, name='{slug}'),")
        return (
            "from django.urls import path\n\nfrom . import views\n\napp_name = 'pages'\n\nurlpatterns = [\n"
            + "\n".join(routes)
            + "\n]\n"
        )

    @staticmethod
    def _django_base_template(pages: list[tuple[str, str]], goal: str = "") -> str:
        if re.search(r"\bbootstrap\b", str(goal), re.I):
            return DjangoTemplates._django_bootstrap_base_template(pages)
        links = "\n".join(
            f"        <a href=\"{{% url 'pages:{slug}' %}}\">{label}</a>"
            for slug, label in pages
        )
        return (
            """{% load static %}
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{% block title %}Northstar{% endblock %}</title>
  <link rel="stylesheet" href="{% static 'css/site.css' %}">
</head>
<body>
  <header class="site-header"><div class="nav-shell"><a class="brand" href="{% url 'pages:home' %}"><span>N</span> Northstar</a><button class="menu-button" type="button" aria-expanded="false" aria-controls="primary-nav">Menu</button><nav id="primary-nav">
"""
            + links
            + """
  </nav></div></header>
  <main>{% block content %}{% endblock %}</main>
  <footer>Northstar · Django and jQuery</footer>
  <script src="https://code.jquery.com/jquery-3.7.1.min.js" integrity="sha256-/JqT3SQfawRcv/BIHPThkBvs0OEvtFFmqPF/lYI/Cxo=" crossorigin="anonymous"></script>
  <script src="{% static 'js/site.js' %}"></script>
</body>
</html>
"""
        )

    @staticmethod
    def _django_bootstrap_base_template(pages: list[tuple[str, str]]) -> str:
        links = "\n".join(
            f'          <li class="nav-item"><a class="nav-link" href="{{% url \'pages:{slug}\' %}}">{label}</a></li>'
            for slug, label in pages
        )
        return (
            """{% load static %}
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{% block title %}Northstar{% endblock %}</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet" integrity="sha384-QWTKZyjpPEjISv5WaRU9OFeRpok6YctnYmDr5pNlyT2bRjXh0JMhjY6hW+ALEwIH" crossorigin="anonymous">
  <link rel="stylesheet" href="{% static 'css/site.css' %}">
</head>
<body>
  <nav class="navbar navbar-expand-lg bg-body-tertiary"><div class="container"><a class="navbar-brand" href="{% url 'pages:home' %}">Northstar</a><button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#primary-nav" aria-controls="primary-nav" aria-expanded="false" aria-label="Toggle navigation"><span class="navbar-toggler-icon"></span></button><div class="collapse navbar-collapse" id="primary-nav"><ul class="navbar-nav ms-auto">
"""
            + links
            + """
  </ul></div></div></nav>
  <main>{% block content %}{% endblock %}</main>
  <footer>Northstar · Django and Bootstrap</footer>
  <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js" integrity="sha384-YvpcrYf0tY3lHB60NNkmXc5s9fDVZLESaAA55NDzOxhy9GkcIdslK1eN7N6jIeHz" crossorigin="anonymous"></script>
  <script src="{% static 'js/site.js' %}"></script>
</body>
</html>
"""
        )

    @staticmethod
    def _django_site_script(goal: str) -> str:
        if re.search(r"\bbootstrap\b", str(goal), re.I):
            return "document.documentElement.classList.add('js-ready');\n"
        return DJANGO_SITE_JS

    @staticmethod
    def _django_page_template(slug: str, label: str) -> str:
        descriptions = {
            "home": "A focused place to begin.",
            "about": "Learn how the work is organized and delivered.",
            "contact": "Start a useful conversation with the team.",
        }
        description = descriptions.get(
            slug, f"Explore {label.lower()} with a clear and responsive experience."
        )
        return (
            "{% extends 'base.html' %}\n{% block title %}"
            + label
            + ' | Northstar{% endblock %}\n{% block content %}\n<section class="hero"><div><p class="eyebrow">Northstar / '
            + label
            + "</p><h1>"
            + label
            + "</h1><p>"
            + description
            + '</p></div></section>\n<section class="content"><h2>Built with purpose</h2><p>This Django page uses shared templates, responsive styles, and progressive frontend behavior.</p></section>\n{% endblock %}\n'
        )

    @staticmethod
    def _django_structure_tests(pages: list[tuple[str, str]], goal: str = "") -> str:
        names = [slug for slug, _label in pages]
        frontend_asset = (
            "bootstrap@5.3.3"
            if re.search(r"\bbootstrap\b", str(goal), re.I)
            else "jquery-3.7.1.min.js"
        )
        return """from pathlib import Path
import unittest


class ProjectStructureTests(unittest.TestCase):
    def test_django_project_and_requested_pages_exist(self):
        root = Path(__file__).parent
        required = %r
        self.assertTrue((root / 'manage.py').is_file())
        self.assertTrue((root / 'config' / 'settings.py').is_file())
        for name in required:
            self.assertTrue((root / 'templates' / f'{name}.html').is_file())

    def test_routes_and_jquery_integration_are_wired(self):
        root = Path(__file__).parent
        routes = (root / 'pages' / 'urls.py').read_text(encoding='utf-8')
        base = (root / 'templates' / 'base.html').read_text(encoding='utf-8')
        for name in %r:
            self.assertIn("name='" + name + "'", routes)
        self.assertIn(%r, base)
        self.assertTrue((root / 'static' / 'js' / 'site.js').is_file())


if __name__ == '__main__':
    unittest.main()
""" % (names, names, frontend_asset)
