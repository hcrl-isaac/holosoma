#include <pinocchio/fwd.hpp>

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "solver.hpp"

namespace py = pybind11;
using namespace cafe;

PYBIND11_MODULE(_core, m) {
  py::class_<ContactParams>(m, "ContactParams")
      .def_readwrite("compliance", &ContactParams::compliance)
      .def_readwrite("internal", &ContactParams::internal)
      .def_readwrite("damping", &ContactParams::damping)
      .def_readwrite("stiffness", &ContactParams::stiffness)
      .def_readwrite("unilateral", &ContactParams::unilateral);

  py::class_<Plant, std::shared_ptr<Plant>>(m, "Plant")
      .def(py::init<const std::string &, double, const Vec3 &>(),
           py::arg("urdf"), py::arg("object_mass") = 0.0,
           py::arg("object_inertia") = Vec3(Vec3::Zero()))
      .def_property_readonly("nq", &Plant::nq)
      .def_property_readonly("nv", &Plant::nv)
      .def_property_readonly("nu", &Plant::nu)
      .def_readwrite("params", &Plant::params)
      .def("add_contact", &Plant::add_contact, py::arg("frame"),
           py::arg("body2") = "world", py::arg("point2") = Vec3(Vec3::Zero()),
           py::arg("rot2") = Mat3(Mat3::Identity()), py::arg("friction") = 0.7,
           py::arg("force_scale") = 0.0, py::arg("barrier") = 1.0)
      .def("move_contact",
           [](Plant &p, int id, const Vec3 &point2) {
             p.contacts.at(id).point2 = point2;
           })
      .def("add_frame", &Plant::add_frame)
      .def("add_point", &Plant::add_point)
      .def("add_sphere", &Plant::add_sphere, py::arg("frame"),
           py::arg("offset"), py::arg("radius"))
      .def("add_sphere_pair", &Plant::add_sphere_pair)
      .def_property_readonly("spheres",
                             [](const Plant &p) {
                               std::vector<std::string> out;
                               for (const auto &s : p.spheres)
                                 out.push_back(s.name);
                               return out;
                             })
      .def_property_readonly("joint_names",
                             [](const Plant &p) {
                               return std::vector<std::string>(
                                   p.model.names.begin() + 2,
                                   p.model.names.begin() + 2 + p.nu());
                             })
      // joint vectors below are over the actuated joints, in joint_names order
      .def_property(
          "effort_limit",
          [](const Plant &p) {
            return Vec(p.model.effortLimit.segment(6, p.nu()));
          },
          [](Plant &p, const Vec &x) {
            p.model.effortLimit.segment(6, p.nu()) = x;
          })
      .def_property(
          "velocity_limit",
          [](const Plant &p) {
            return Vec(p.model.velocityLimit.segment(6, p.nu()));
          },
          [](Plant &p, const Vec &x) {
            p.model.velocityLimit.segment(6, p.nu()) = x;
          })
      .def_property(
          "lower",
          [](const Plant &p) {
            return Vec(p.model.lowerPositionLimit.segment(7, p.nu()));
          },
          [](Plant &p, const Vec &x) {
            p.model.lowerPositionLimit.segment(7, p.nu()) = x;
          })
      .def_property(
          "upper",
          [](const Plant &p) {
            return Vec(p.model.upperPositionLimit.segment(7, p.nu()));
          },
          [](Plant &p, const Vec &x) {
            p.model.upperPositionLimit.segment(7, p.nu()) = x;
          })
      .def_property(
          "armature",
          [](const Plant &p) {
            return Vec(p.model.armature.segment(6, p.nu()));
          },
          [](Plant &p, const Vec &x) {
            p.model.armature.segment(6, p.nu()) = x;
          })
      .def_property(
          "damping",
          [](const Plant &p) {
            return Vec(p.model.damping.segment(6, p.nu()));
          },
          [](Plant &p, const Vec &x) {
            p.model.damping.segment(6, p.nu()) = x;
          })
      .def(
          "forward",
          [](const Plant &p, const Vec &q, const Vec &v, const Vec &u,
             const std::vector<int> &active) {
            Workspace w(p);
            forward(p, w, q, v, u, active);
            Vec lambda = Vec::Zero(3 * active.size());
            for (size_t i = 0; i < active.size(); ++i)
              if (w.slot[i] >= 0)
                lambda.segment<3>(3 * i) = w.lambda.segment<3>(3 * w.slot[i]);
            return py::make_tuple(w.a, lambda);
          },
          "Joint acceleration and stacked world contact forces.")
      .def("centroidal", [](const Plant &p, const Vec &q, const Vec &v) {
        Workspace w(p);
        Vec out;
        centroidal(p, w, q, v, out, nullptr);
        return out;
      });

  py::enum_<StageKind>(m, "StageKind")
      .value("WHOLE_BODY", StageKind::kWholeBody)
      .value("PROJECTION", StageKind::kProjection)
      .value("CENTROIDAL", StageKind::kCentroidal);

  py::class_<Stage>(m, "Stage")
      .def(py::init<>())
      .def_readwrite("kind", &Stage::kind)
      .def_readwrite("dt", &Stage::dt)
      .def_readwrite("weight", &Stage::weight)
      .def_readwrite("active", &Stage::active)
      .def_readwrite("closing", &Stage::closing)
      .def_readwrite("open", &Stage::open)
      .def_readwrite("q_ref", &Stage::q_ref)
      .def_readwrite("v_ref", &Stage::v_ref)
      .def_readwrite("u_ref", &Stage::u_ref)
      .def_readwrite("q_weight", &Stage::q_weight)
      .def_readwrite("point_ref", &Stage::point_ref)
      .def_readwrite("point_weight", &Stage::point_weight)
      .def_readwrite("c_ref", &Stage::c_ref)
      .def_readwrite("contact_pos", &Stage::contact_pos)
      .def_readwrite("cone_mult", &Stage::cone_mult);

  py::class_<Barrier>(m, "Barrier")
      .def(py::init(
               [](double eps, double delta) { return Barrier{eps, delta}; }),
           py::arg("eps"), py::arg("delta"))
      .def_readwrite("eps", &Barrier::eps)
      .def_readwrite("delta", &Barrier::delta);

  py::class_<Weights>(m, "Weights")
      .def(py::init<>())
      .def_readwrite("q", &Weights::q)
      .def_readwrite("v", &Weights::v)
      .def_readwrite("u", &Weights::u)
      .def_readwrite("point", &Weights::point)
      .def_readwrite("landing", &Weights::landing)
      .def_readwrite("grasp", &Weights::grasp)
      .def_readwrite("touch", &Weights::touch)
      .def_readwrite("centroidal", &Weights::centroidal)
      .def_readwrite("centroidal_force", &Weights::centroidal_force)
      .def_readwrite("torque", &Weights::torque)
      .def_readwrite("joint", &Weights::joint)
      .def_readwrite("joint_vel", &Weights::joint_vel)
      .def_readwrite("friction", &Weights::friction)
      .def_readwrite("clearance", &Weights::clearance)
      .def_readwrite("palm_clearance", &Weights::palm_clearance)
      .def_readwrite("centroidal_friction", &Weights::centroidal_friction)
      .def_readwrite("min_force", &Weights::min_force)
      .def_readwrite("self_contact", &Weights::self_contact)
      .def_readwrite("self_margin", &Weights::self_margin)
      .def_readwrite("cone_rho", &Weights::cone_rho);

  py::class_<Options>(m, "Options")
      .def(py::init<>())
      .def_readwrite("max_iters", &Options::max_iters)
      .def_readwrite("threads", &Options::threads)
      .def_readwrite("cost_tol", &Options::cost_tol)
      .def_readwrite("feas_tol", &Options::feas_tol)
      .def_readwrite("reg", &Options::reg)
      .def_readwrite("verbose", &Options::verbose);

  py::class_<Result>(m, "Result")
      .def_readonly("xs", &Result::xs)
      .def_readonly("us", &Result::us)
      .def_readonly("K", &Result::K)
      .def_readonly("cost", &Result::cost)
      .def_readonly("gap", &Result::gap)
      .def_readonly("expected", &Result::expected)
      .def_readonly("iters", &Result::iters)
      .def_readonly("converged", &Result::converged)
      .def_readonly("costs", &Result::costs)
      .def_readonly("gaps", &Result::gaps)
      .def_readonly("steps", &Result::steps);

  py::class_<Solver>(m, "Solver")
      .def(py::init(
          [](std::shared_ptr<Plant> p, const Weights &w, const Options &o) {
            return std::make_unique<Solver>(p, w, o);
          }))
      .def_readwrite("options", &Solver::options)
      .def_readwrite("weights", &Solver::weights)
      .def_readonly("mass", &Solver::mass)
      .def("solve", &Solver::solve, py::call_guard<py::gil_scoped_release>(),
           py::arg("stages"), py::arg("x0"), py::arg("xs"), py::arg("us"))
      .def("cone", &Solver::cone, py::arg("stage"), py::arg("x"), py::arg("u"))
      .def("integrate", &Solver::integrate)
      .def("difference", &Solver::difference)
      .def(
          "eval",
          [](const Solver &s, const Stage &stage, const Stage *next,
             const Vec &x, const Vec &u, bool diff) {
            Workspace w(*s.plant);
            Solver::Node n;
            s.eval(w, stage, next, x, u, n, diff);
            py::dict d;
            d["xnext"] = n.xnext;
            d["cost"] = n.cost;
            if (diff) {
              d["lx"] = n.lx, d["lu"] = n.lu, d["lxx"] = n.lxx;
              if (next)
                d["Fx"] = n.Fx, d["Fu"] = n.Fu;
            }
            return d;
          },
          py::arg("stage"), py::arg("next"), py::arg("x"), py::arg("u"),
          py::arg("diff") = true);
}
