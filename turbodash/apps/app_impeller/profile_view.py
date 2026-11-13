"""View one span of an already accepted blade without rebuilding geometry."""

from flask import jsonify, request

from . import model, plots


def section_view(config, span, fingerprint=None):
    """Evaluate one actual section from the completed Python design cache."""
    span = plots._profile_span(span)
    geometry = model.cached_geometry(config, fingerprint)
    packet = plots.profile_section_data(geometry, span)
    return dict(span=span, fingerprint=geometry.fingerprint, geometry_plot=packet)


def register(app):
    prefix = app.config.routes_pathname_prefix.rstrip("/")

    @app.server.route(prefix + "/_impeller_profiles/section", methods=["POST"])
    def blade_section_view():
        try:
            payload = request.get_json()
            span = plots._profile_span(payload["span"])
            config = payload["config"]
            fingerprint = payload.get("fingerprint")
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return jsonify(error=str(error)), 400
        try:
            geometry = model.cached_geometry(config, fingerprint)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return jsonify(error=str(error)), 409
        try:
            packet = plots.profile_section_data(geometry, span)
            response = jsonify(
                span=span,
                fingerprint=geometry.fingerprint,
                geometry_plot=packet,
            )
            response.headers["Cache-Control"] = "no-store"
            return response
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            return jsonify(error=str(error)), 400
