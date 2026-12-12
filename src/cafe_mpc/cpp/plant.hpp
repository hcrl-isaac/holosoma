// Whole-body robot (plus optional free object) dynamics with scheduled point
// contacts, and their derivatives.
#pragma once

#include <pinocchio/fwd.hpp>

#include <array>
#include <string>
#include <vector>

#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>

namespace cafe {

using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

// A point on `joint1` held still relative to a frame on `joint2` (0 = the
// world), whose z axis is the contact normal pointing from body 2 to body 1.
struct Contact {
  std::string name;
  pinocchio::JointIndex joint1 = 0;
  Vec3 point1 = Vec3::Zero();
  pinocchio::JointIndex joint2 = 0;
  Vec3 point2 = Vec3::Zero();
  Mat3 rot2 = Mat3::Identity();
  double friction = 0.7;
  double force_scale = 0; // N, what the friction barrier measures forces by;
                          // 0 = the whole system's weight
  double barrier = 1;     // multiplies the friction barrier
};

struct TrackedPoint {
  std::string name;
  pinocchio::JointIndex joint = 0;
  Vec3 point = Vec3::Zero();
};

// A sphere fixed on a link, for keeping two links apart.
struct Sphere {
  std::string name;
  pinocchio::JointIndex joint = 0;
  Vec3 point = Vec3::Zero();
  double radius = 0;
};

struct ContactParams {
  double compliance = 1e-4; // acceleration per newton
  double internal = 1.0;    // the same for forces that cancel within one rigid
                            // body, which no motion determines
  double damping = 20.0;    // 1/s, on the relative point velocity
  double stiffness = 100.0; // 1/s^2, on the gap along the contact normal
  bool unilateral = false;  // release closed contacts that would have to pull
};

class Plant {
public:
  Plant(const std::string &urdf, double object_mass,
        const Vec3 &object_inertia);

  int nq() const { return model.nq; }
  int nv() const { return model.nv; }
  int nu() const { return nu_; }
  int ndx() const { return 2 * model.nv; }

  int add_contact(const std::string &frame1, const std::string &body2,
                  const Vec3 &point2, const Mat3 &rot2, double friction,
                  double force_scale, double barrier);
  // A point fixed at `offset` in an existing frame, to use as a contact.
  void add_frame(const std::string &name, const std::string &parent,
                 const Vec3 &offset);
  int add_point(const std::string &frame);
  // A sphere at `offset` in an existing frame; pairs of spheres are kept apart.
  int add_sphere(const std::string &frame, const Vec3 &offset, double radius);
  void add_sphere_pair(int a, int b);

  pinocchio::Model model;
  ContactParams params;
  std::vector<Contact> contacts;
  std::vector<TrackedPoint> points;
  std::vector<Sphere> spheres;
  std::vector<std::array<int, 2>> sphere_pairs;

private:
  int nu_ = 0;
};

// Active contacts between the same two bodies: rows in the stacked force, and
// the projector onto the force patterns that cancel within the body, in
// joint1's axes.
struct ContactGroup {
  std::vector<int> rows;
  pinocchio::JointIndex joint = 0;
  Mat internal;
};

// Scratch memory for one thread.
struct Workspace {
  explicit Workspace(const Plant &plant);

  pinocchio::Data data;
  PINOCCHIO_ALIGNED_STD_VECTOR(pinocchio::Force) fext;
  Mat M, J, MinvJt, A, dtau_dq, dtau_dv, dtau_da;
  Vec a, lambda;
  Eigen::LLT<Mat> lltM, lltA;
  std::vector<int> active; // contacts closed after releases
  std::vector<int>
      slot; // per requested contact, its row in active; -1 released
  std::vector<ContactGroup> groups;
  Mat da, dl; // filled by forward_diff, over (q, v, u)
};

// Acceleration w.a and contact forces w.lambda (world axes, on body 1, one per
// w.active) with the contacts in `active` closed; w.slot maps between the two.
void forward(const Plant &plant, Workspace &w, const Vec &q, const Vec &v,
             const Vec &u, const std::vector<int> &active);

// Derivatives at the last `forward` call's point: w.da and w.dl. Leaves
// w.data's kinematics and w.data.J current.
void forward_diff(const Plant &plant, Workspace &w, const Vec &q, const Vec &v);

// Post-impact velocity when the contacts in `active` close with no slip or
// rebound.
void impact(const Plant &plant, Workspace &w, const Vec &q, const Vec &v,
            const std::vector<int> &active, Vec &vplus, Mat *dq, Mat *dv);

// Center of mass, linear momentum and angular momentum about it (9), with
// derivatives over (q, v) when `dx` is given.
void centroidal(const Plant &plant, Workspace &w, const Vec &q, const Vec &v,
                Vec &out, Mat *dx);

// World-aligned translational Jacobian of a point and, optionally, its link's
// angular one. Needs w.data.J.
void point_jacobian(const Plant &plant, const Workspace &w,
                    pinocchio::JointIndex joint, const Vec3 &point,
                    Eigen::Ref<Mat> linear, Mat *angular);

Mat3 skew(const Vec3 &v);

} // namespace cafe
