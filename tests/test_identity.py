"""The tool declares every library it imports; the declaration is the identity."""

from tcat_tool.sdk.identity import import_closure

from tcat_fit.cli import FIT


def test_the_tool_declares_every_tcat_library_it_imports():
    measured = import_closure("tcat_fit") - {"tcat_fit"}
    assert measured <= set(FIT.libraries), (
        f"imported but not declared: {sorted(measured - set(FIT.libraries))} -- an undeclared "
        "library is a behaviour change that never reaches the artifact id")


def test_nothing_is_declared_that_is_not_imported():
    measured = import_closure("tcat_fit") - {"tcat_fit"}
    assert set(FIT.libraries) <= measured, sorted(set(FIT.libraries) - measured)


def test_the_spoke_is_this_repository():
    assert FIT.spoke == "tcat-fit"
