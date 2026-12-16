// Multiple-shooting iLQR over a horizon whose stages may drop from whole-body
// to centroidal dynamics.
#pragma once

#include <memory>

#include "plant.hpp"

namespace cafe {

enum class StageKind { kWholeBody, kProjection, kCentroidal };

// One node of the horizon. The last stage of a problem has only its state cost.
struct Stage {
  StageKind kind = StageKind::kWholeBody;
  double dt = 0.01;
  double weight = 1.0;      // multiplies every tracking cost of the stage
  std::vector<int> active;  // contacts closed during the stage
  std::vector<int> closing; // subset that closes as the stage starts: an
                            // impact, at zero height
  std::vector<int> open;    // contacts whose height must stay positive
  Vec q_ref, v_ref, u_ref;  // whole-body
  Mat point_ref;            // 3 x points, world
  Vec point_weight;         // per tracked point, on top of Weights::point
  Vec c_ref;                // centroidal (9)
  Mat contact_pos;          // 3 x active, world, where centroidal forces act
  Mat cone_mult; // 5 x active, friction-cone multipliers; empty reads as zero
  Vec q_weight;  // per tangent coordinate, times Weights::q; empty is ones
};

struct Barrier {
  double eps = 0.0;   // weight; 0 switches the constraint off
  double delta = 0.1; // margin below which the log is replaced by a quadratic
};

struct Weights {
  Vec q, v, u; // tangent of q, v, and torque as a fraction of its limit
  Vec3 point = Vec3::Zero();
  double landing = 0.0; // height of a point as it closes
  double touch = 0.0;   // speed of a point just before it closes
  double grasp = 0.0;   // distance from its spot on a moving body as it closes
  Vec centroidal = Vec::Zero(
      9); // com [m], linear [m/s] and angular [m^2/s] momentum per unit mass
  double centroidal_force = 0.0; // force as a fraction of body weight
  Barrier torque, joint, joint_vel, friction, clearance, centroidal_friction;
  Barrier palm_clearance;    // clearance for contacts between two bodies
  double min_force = 0.0;    // per closed contact, as a fraction of body weight
  double self_contact = 0.0; // quadratic, on how far a sphere pair is inside
  double self_margin = 0.0;  // m, the gap at which it starts
  double cone_rho = 0.0; // friction-cone augmented-Lagrangian penalty; 0 off
};

struct Options {
  int max_iters = 4;
  int threads = 4;
  double cost_tol = 1e-3;
  double feas_tol = 1e-3;
  double reg = 1e-8;
  bool verbose = false;
};

struct Result {
  std::vector<Vec> xs, us;
  std::vector<Mat> K; // feedback u = us + K (x - xs)
  double cost = 0, gap = 0, expected = 0;
  int iters = 0;
  bool converged = false;
  std::vector<double> costs, gaps, steps;
};

class Solver {
public:
  Solver(std::shared_ptr<const Plant> plant, Weights weights, Options options);

  Result solve(const std::vector<Stage> &stages, const Vec &x0,
               std::vector<Vec> xs, std::vector<Vec> us);

  // One stage's next state, cost and derivatives, for tests and rollouts.
  struct Node {
    Vec xnext, lx, lu, gap;
    Mat Fx, Fu, lxx, lux, luu;
    double cost = 0;
  };
  void eval(Workspace &w, const Stage &s, const Stage *next, const Vec &x,
            const Vec &u, Node &n, bool diff) const;

  // Friction-cone rows (5 x active) of a whole-body stage's solved forces,
  // positive inside the cone. Not thread-safe.
  Mat cone(const Stage &s, const Vec &x, const Vec &u);

  int nx(const Stage &s) const;
  int ndx(const Stage &s) const;
  int nu(const Stage &s) const;
  Vec integrate(const Stage &s, const Vec &x, const Vec &dx) const;
  Vec difference(const Stage &s, const Vec &x0, const Vec &x1) const;

  std::shared_ptr<const Plant> plant;
  Weights weights;
  Options options;
  double mass = 0;

private:
  void eval_whole_body(Workspace &w, const Stage &s, const Stage *next,
                       const Vec &x, const Vec &u, Node &n, bool diff) const;
  void eval_centroidal(const Stage &s, bool last, const Vec &x, const Vec &u,
                       Node &n, bool diff) const;
  std::vector<std::unique_ptr<Workspace>> work_;
};

} // namespace cafe
