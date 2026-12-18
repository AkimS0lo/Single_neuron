#!/usr/bin/env python3
# Based on https://python101.readthedocs.io/pl/latest/pygame/pong/#
import pygame
from typing import Type
import skfuzzy as fuzz
import skfuzzy.control as fuzzcontrol
import numpy as np


FPS = 60


class Board:
    def __init__(self, width: int, height: int):
        self.surface = pygame.display.set_mode((width, height), 0, 32)
        pygame.display.set_caption("AIFundamentals - PongGame")

    def draw(self, *args):
        background = (0, 0, 0)
        self.surface.fill(background)
        for drawable in args:
            drawable.draw_on(self.surface)

        pygame.display.update()


class Drawable:
    def __init__(self, x: int, y: int, width: int, height: int, color=(255, 255, 255)):
        self.width = width
        self.height = height
        self.color = color
        self.surface = pygame.Surface(
            [width, height], pygame.SRCALPHA, 32
        ).convert_alpha()
        self.rect = self.surface.get_rect(x=x, y=y)

    def draw_on(self, surface):
        surface.blit(self.surface, self.rect)


class Ball(Drawable):
    def __init__(
        self,
        x: int,
        y: int,
        radius: int = 20,
        color=(255, 10, 0),
        speed: int = 3,
    ):
        super(Ball, self).__init__(x, y, radius, radius, color)
        pygame.draw.ellipse(self.surface, self.color, [0, 0, self.width, self.height])
        self.x_speed = speed
        self.y_speed = speed
        self.start_speed = speed
        self.start_x = x
        self.start_y = y
        self.start_color = color
        self.last_collision = 0

    def bounce_y(self):
        self.y_speed *= -1

    def bounce_x(self):
        self.x_speed *= -1

    def bounce_y_power(self):
        self.color = (
            self.color[0],
            self.color[1] + 10 if self.color[1] < 255 else self.color[1],
            self.color[2],
        )
        pygame.draw.ellipse(self.surface, self.color, [0, 0, self.width, self.height])
        self.x_speed *= 1.1
        self.y_speed *= 1.1
        self.bounce_y()

    def reset(self):
        self.rect.x = self.start_x
        self.rect.y = self.start_y
        self.x_speed = self.start_speed
        self.y_speed = self.start_speed
        self.color = self.start_color
        self.bounce_y()

    def move(self, board: Board, *args):
        self.rect.x += round(self.x_speed)
        self.rect.y += round(self.y_speed)

        if self.rect.x < 0 or self.rect.x > (
            board.surface.get_width() - self.rect.width
        ):
            self.bounce_x()

        if self.rect.y < 0 or self.rect.y > (
            board.surface.get_height() - self.rect.height
        ):
            self.reset()

        timestamp = pygame.time.get_ticks()
        if timestamp - self.last_collision < FPS * 4:
            return

        for racket in args:
            if self.rect.colliderect(racket.rect):
                self.last_collision = pygame.time.get_ticks()
                if (self.rect.right < racket.rect.left + racket.rect.width // 4) or (
                    self.rect.left > racket.rect.right - racket.rect.width // 4
                ):
                    self.bounce_y_power()
                else:
                    self.bounce_y()


class Racket(Drawable):
    def __init__(
        self,
        x: int,
        y: int,
        width: int = 80,
        height: int = 20,
        color=(255, 255, 255),
        max_speed: int = 10,
    ):
        super(Racket, self).__init__(x, y, width, height, color)
        self.max_speed = max_speed
        self.surface.fill(color)

    def move(self, x: int, board: Board):
        delta = x - self.rect.x
        delta = self.max_speed if delta > self.max_speed else delta
        delta = -self.max_speed if delta < -self.max_speed else delta
        delta = 0 if (self.rect.x + delta) < 0 else delta
        delta = (
            0
            if (self.rect.x + self.width + delta) > board.surface.get_width()
            else delta
        )
        self.rect.x += delta


class Player:
    def __init__(self, racket: Racket, ball: Ball, board: Board) -> None:
        self.ball = ball
        self.racket = racket
        self.board = board

    def move(self, x: int):
        self.racket.move(x, self.board)

    def move_manual(self, x: int):
        """
        Do nothing, control is defined in derived classes
        """
        pass

    def act(self, x_diff: int, y_diff: int):
        """
        Do nothing, control is defined in derived classes
        """
        pass


class PongGame:
    def __init__(
        self, width: int, height: int, player1: Type[Player], player2: Type[Player]
    ):
        pygame.init()
        self.board = Board(width, height)
        self.fps_clock = pygame.time.Clock()
        self.ball = Ball(width // 2, height // 2)

        self.opponent_paddle = Racket(x=width // 2, y=0)
        self.oponent = player1(self.opponent_paddle, self.ball, self.board)

        self.player_paddle = Racket(x=width // 2, y=height - 20)
        self.player = player2(self.player_paddle, self.ball, self.board)

    def run(self):
        while not self.handle_events():
            self.ball.move(self.board, self.player_paddle, self.opponent_paddle)
            self.board.draw(
                self.ball,
                self.player_paddle,
                self.opponent_paddle,
            )
            self.oponent.act(
                self.oponent.racket.rect.centerx - self.ball.rect.centerx,
                self.oponent.racket.rect.centery - self.ball.rect.centery,
            )
            self.player.act(
                self.player.racket.rect.centerx - self.ball.rect.centerx,
                self.player.racket.rect.centery - self.ball.rect.centery,
            )
            self.fps_clock.tick(FPS)

    def handle_events(self):
        for event in pygame.event.get():
            if (event.type == pygame.QUIT) or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                pygame.quit()
                return True
        keys = pygame.key.get_pressed()
        if keys[pygame.constants.K_LEFT]:
            self.player.move_manual(0)
        elif keys[pygame.constants.K_RIGHT]:
            self.player.move_manual(self.board.surface.get_width())
        return False


class NaiveOponent(Player):
    def __init__(self, racket: Racket, ball: Ball, board: Board):
        super(NaiveOponent, self).__init__(racket, ball, board)

    def act(self, x_diff: int, y_diff: int):
        x_cent = self.ball.rect.centerx
        self.move(x_cent)


class HumanPlayer(Player):
    def __init__(self, racket: Racket, ball: Ball, board: Board):
        super(HumanPlayer, self).__init__(racket, ball, board)

    def move_manual(self, x: int):
        self.move(x)

#
# ----------------------------------
# DO NOT MODIFY CODE ABOVE THIS LINE
# ----------------------------------


# import matplotlib.pyplot as plt


class MamdaniPlayer(Player):
    def __init__(self, racket: Racket, ball: Ball, board: Board):
        super(MamdaniPlayer, self).__init__(racket, ball, board)

        x_dist = fuzz.control.Antecedent(universe=range(-800, 801), label="x_dist")
        y_dist = fuzz.control.Antecedent(universe=range(-400, 401), label="y_dist")
        velocity = fuzz.control.Consequent(universe=range(-10, 11), label="velocity")

        x_dist["far_left"] = fuzz.trapmf(x_dist.universe, [-800, -800, -300, -80])
        x_dist["left"] = fuzz.trimf(x_dist.universe, [-180, -60, 0])
        x_dist["center"] = fuzz.trimf(x_dist.universe, [-30, 0, 30])
        x_dist["right"] = fuzz.trimf(x_dist.universe, [0, 60, 180])
        x_dist["far_right"] = fuzz.trapmf(x_dist.universe, [80, 300, 800, 800])

        y_dist["close"] = fuzz.trapmf(y_dist.universe, [0, 0, 50, 100])
        y_dist["medium"] = fuzz.trimf(y_dist.universe, [50, 150, 250])
        y_dist["far"] = fuzz.trapmf(y_dist.universe, [150, 250, 400, 400])

        velocity["fast_left"] = fuzz.trimf(velocity.universe, [-10, -10, -7])
        velocity["slow_left"] = fuzz.trimf(velocity.universe, [-5, -3, 0])
        velocity["zero"] = fuzz.trimf(velocity.universe, [-1, 0, 1])
        velocity["slow_right"] = fuzz.trimf(velocity.universe, [0, 3, 5])
        velocity["fast_right"] = fuzz.trimf(velocity.universe, [7, 10, 10])

        rules = [
            fuzzcontrol.Rule(y_dist["far"] & x_dist["far_left"], velocity["fast_right"]),
            fuzzcontrol.Rule(y_dist["far"] & x_dist["left"], velocity["fast_right"]),
            fuzzcontrol.Rule(y_dist["far"] & x_dist["center"], velocity["zero"]),
            fuzzcontrol.Rule(y_dist["far"] & x_dist["right"], velocity["fast_left"]),
            fuzzcontrol.Rule(y_dist["far"] & x_dist["far_right"], velocity["fast_left"]),

            fuzzcontrol.Rule(y_dist["medium"] & x_dist["far_left"], velocity["fast_right"]),
            fuzzcontrol.Rule(y_dist["medium"] & x_dist["left"], velocity["fast_right"]),
            fuzzcontrol.Rule(y_dist["medium"] & x_dist["center"], velocity["zero"]),
            fuzzcontrol.Rule(y_dist["medium"] & x_dist["right"], velocity["fast_left"]),
            fuzzcontrol.Rule(y_dist["medium"] & x_dist["far_right"], velocity["fast_left"]),
            
            fuzzcontrol.Rule(y_dist["close"] & x_dist["far_left"], velocity["fast_right"]),
            fuzzcontrol.Rule(y_dist["close"] & x_dist["left"], velocity["fast_right"]),
            fuzzcontrol.Rule(y_dist["close"] & x_dist["center"], velocity["zero"]),
            fuzzcontrol.Rule(y_dist["close"] & x_dist["right"], velocity["fast_left"]),
            fuzzcontrol.Rule(y_dist["close"] & x_dist["far_right"], velocity["fast_left"]),
        ]

        self.racket_controller = fuzzcontrol.ControlSystem(rules)

    def act(self, x_diff: int, y_diff: int):
        velocity = self.make_decision(x_diff, y_diff)
        self.move(self.racket.rect.x + velocity)

    def make_decision(self, x_diff: int, y_diff: int):
        controller = fuzzcontrol.ControlSystemSimulation(self.racket_controller)

        controller.input["x_dist"] = x_diff
        controller.input["y_dist"] = y_diff

        controller.compute()

        velocity = controller.output["velocity"]

        # print(
        #     f"x_diff={x_diff}, "
        #     f"y_diff={y_diff}, "
        #     f"velocity={velocity:.2f}"
        # )

        return velocity



class DataRecordingPlayer(MamdaniPlayer):
    def __init__(self, racket, ball, board):
        super().__init__(racket, ball, board)
        self.samples = []

    def act(self, x_diff: int, y_diff: int):
        # Получаем решение fuzzy-контроллера
        velocity = self.make_decision(x_diff, y_diff)

        # Сохраняем только решения с заметным направлением движения
        if abs(velocity) >= 0.5:
            label = 0 if velocity < 0 else 1

            self.samples.append([
                x_diff,
                y_diff,
                label
            ])

        # Двигаем ракетку так же, как обычный MamdaniPlayer
        self.move(self.racket.rect.x + velocity)



class TSKPlayer(Player):
    def __init__(self, racket: Racket, ball: Ball, board: Board):
        super(TSKPlayer, self).__init__(racket, ball, board)
        # self.x_universe = np.arange...
        # self.x_mf = {
        #     "far_left": fuzz.trapmf(
        #         self.x_universe,
        #         [
        #             ...
        #         ],
        #     ),
        #     ...
        # }
        # ...
        # self.velocity_fx = {
        #     "f_slow_left": lambda x_diff, y_diff: -1 * (abs(x_diff) + y_diff),
        #     ...
        # }

        # visualize TSK
        # plt.figure()
        # for name, mf in self.x_mf.items():
        #     plt.plot(self.x_universe, mf, label=name)
        # plt.legend()
        # plt.show()
        # ...

    def act(self, x_diff: int, y_diff: int):
        velocity = self.make_decision(x_diff, y_diff)
        self.move(self.racket.rect.x + velocity)

    def make_decision(self, x_diff: int, y_diff: int):
        # x_vals = {
        #     name: fuzz.interp_membership(self.x_universe, mf, x_diff)
        #     for name, mf in self.x_mf.items()
        # }
        # ...
        # rule activations with Zadeh norms
        # activations = {
        #     "f_slow_left": max(
        #         [
        #             min(x_vals...),
        #             min(x_vals...),
        #         ]
        #     ),
        #     ...
        # }

        # velocity = sum(
        #     activations[val] * self.velocity_fx[val](x_diff, y_diff)
        #     for val in activations
        # ) / sum(activations[val] for val in activations)

        return 0


if __name__ == "__main__":
    game = PongGame(
        800,
        400,
        NaiveOponent,
        DataRecordingPlayer
    )

    game.run()

    samples = np.array(game.player.samples)

    np.savetxt(
        "pong_samples.csv",
        samples,
        delimiter=",",
        header="x_diff,y_diff,label",
        comments="",
        fmt="%.2f"
    )

    print(f"Saved {len(samples)} samples!")

labels, counts = np.unique(samples[:, 2], return_counts=True)

for label, count in zip(labels, counts):
    print(f"Class {int(label)}: {count} samples")
    