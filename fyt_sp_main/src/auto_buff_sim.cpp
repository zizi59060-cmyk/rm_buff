#include <fmt/core.h>
#include <chrono>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include "io/ros2camera.hpp"
#include "io/simboard.hpp"

#include "tasks/auto_buff/buff_aimer.hpp"
#include "tasks/auto_buff/buff_detector.hpp"
#include "tasks/auto_buff/buff_solver.hpp"
#include "tasks/auto_buff/buff_target.hpp"

#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"

const std::string keys =
  "{help h usage ? |                     | 输出命令行参数说明 }"
  "{@config-path   | configs/sim_buff.yaml | yaml配置文件路径}";

int main(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }

  const auto config_path = cli.get<std::string>(0);
  auto yaml = YAML::LoadFile(config_path);

  const std::string sim_buff_mode =
    yaml["sim_buff_mode"] ? yaml["sim_buff_mode"].as<std::string>() : "big";
  const bool use_big_buff = (sim_buff_mode != "small");

  tools::Plotter plotter;
  tools::Exiter exiter;

  io::SimBoard simboard(config_path);
  io::ROS2Camera camera(config_path);

  auto_buff::Buff_Detector buff_detector(config_path);
  auto_buff::Solver buff_solver(config_path);
  std::unique_ptr<auto_buff::Target> buff_target;
  if (use_big_buff) {
    buff_target = std::make_unique<auto_buff::BigTarget>();
  } else {
    buff_target = std::make_unique<auto_buff::SmallTarget>();
  }
  auto_buff::Aimer buff_aimer(config_path);

  cv::Mat img;
  double last_cmd_yaw = 0.0;
  double last_cmd_pitch = 0.0;

  while (!exiter.exit()) {
    std::chrono::steady_clock::time_point timestamp;
    camera.read(img, timestamp);
    if (img.empty()) continue;

    // 1) 云台绝对姿态
    Eigen::Quaterniond q = simboard.imu_at(timestamp - std::chrono::milliseconds(1));
    buff_solver.set_R_gimbal2world(q);

    // 2) 相机外参由仿真器 /tf 实时提供
    Eigen::Matrix3d R_camera2gimbal;
    Eigen::Vector3d t_camera2gimbal;
    if (simboard.camera2gimbal(R_camera2gimbal, t_camera2gimbal)) {
      buff_solver.set_camera2gimbal(R_camera2gimbal, t_camera2gimbal);
    }

    cv::Mat vis = img.clone();

    // 3) detect
    std::optional<auto_buff::PowerRune> rune_opt = buff_detector.detect(vis);

    io::Command command{};
    command.control = false;
    command.shoot   = false;
    command.yaw     = 0.0;
    command.pitch   = 0.0;

    if (rune_opt.has_value()) {
      auto & rune = rune_opt.value();

      // 4) PnP/world solve
      buff_solver.solve(rune_opt);

      // 5) target update
      if (!rune.is_unsolve()) {
        buff_target->get_target(rune_opt, timestamp);
      } else {
        std::optional<auto_buff::PowerRune> empty;
        buff_target->get_target(empty, timestamp);
      }

      // 6) aim
      auto ts_for_aim = timestamp;
      command = buff_aimer.aim(*buff_target, ts_for_aim, simboard.bullet_speed, true);

      if (!buff_target->is_unsolve()) {
        const auto & p = rune_opt.value();
        data:
        {
          nlohmann::json data;
          data["mode"] = use_big_buff ? "buff_sim_big" : "buff_sim_small";
          data["buff_R_yaw"] = p.ypd_in_world[0];
          data["buff_R_pitch"] = p.ypd_in_world[1];
          data["buff_R_dis"] = p.ypd_in_world[2];
          data["buff_yaw"] = p.ypr_in_world[0] * 57.3;
          data["buff_pitch"] = p.ypr_in_world[1] * 57.3;
          data["buff_roll"] = p.ypr_in_world[2] * 57.3;

          Eigen::Vector3d ypr = tools::eulers(buff_solver.R_gimbal2world(), 2, 1, 0);
          data["gimbal_yaw"] = ypr[0] * 57.3;
          data["gimbal_pitch"] = ypr[1] * 57.3;

          if (command.control) {
            data["cmd_yaw"] = command.yaw * 57.3;
            data["cmd_pitch"] = command.pitch * 57.3;
            data["shoot"] = command.shoot ? 1 : 0;
          }
          plotter.plot(data);
        }
      }
    } else {
      std::optional<auto_buff::PowerRune> empty;
      buff_target->get_target(empty, timestamp);
    }

    // 7) send to simulator
    if (command.control) {
      last_cmd_yaw = command.yaw;
      last_cmd_pitch = command.pitch;
    }
    simboard.send(command);

    // 8) debug draw
    tools::draw_text(
      vis,
      fmt::format("MODE: {}",
                  use_big_buff ? "BUFF_SIM_BIG" : "BUFF_SIM_SMALL"),
      {10, 30}, {255, 255, 255});

    tools::draw_text(
      vis,
      fmt::format("SETPOINT cmd_yaw:{:.2f} cmd_pitch:{:.2f} shoot:{} ctrl:{}",
                  last_cmd_yaw * 57.3, last_cmd_pitch * 57.3,
                  (int)command.shoot, (int)command.control),
      {10, 60}, {154, 50, 205});

    cv::Mat vis_show;
    cv::resize(vis, vis_show, {}, 0.5, 0.5, cv::INTER_AREA);
    cv::imshow("buff_sim", vis_show);

    if (cv::waitKey(1) == 'q') break;
  }

  return 0;
}