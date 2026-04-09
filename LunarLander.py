"""
Lunar Lander
Made with Gymnasium
January 2025 - Machine Learning Classes
University Carlos III of Madrid

This template uses the Gymnasium LunarLander-v3 environment.
Students will implement a rule-based agent to land the spacecraft.
"""

import gymnasium as gym
import sys
import time
import pygame
import csv
import math
import joblib
import pandas as pd  

# GRAVITY setting
# Moon gravity   -> -1.62
# Mars gravity   -> -3.72
# Earth gravity  -> -9.81 (default, very hard!)
GRAVITY = -9.81

# Agent mode: Set to True to use the Tutorial 1 agent, False for keyboard control
USE_AGENT = False
USE_ML_AGENT = True
DATA_MODE  = "keyboard"   # NEW  ("agent" or "keyboard")
DATA_SPLIT = "test"   # NEW  ("training" or "test")

# Environment configuration
ENV_NAME = "LunarLander-v3"

# Action definitions
ACTION_NOTHING = 0      # Do nothing
ACTION_LEFT_ENGINE = 1  # Fire left orientation engine
ACTION_MAIN_ENGINE = 2  # Fire main engine (downward thrust)
ACTION_RIGHT_ENGINE = 3 # Fire right orientation engine

# GAME STATE CLASS
class GameState:
    def __init__(self, observation):
        """
        Initialize game state from Gymnasium observation.
        
        The LunarLander-v3 observation space consists of 8 values:
        - obs[0]: x position (horizontal position of the lander)
        - obs[1]: y position (vertical position of the lander)
        - obs[2]: x velocity (horizontal velocity)
        - obs[3]: y velocity (vertical velocity)
        - obs[4]: angle (lander angle)
        - obs[5]: angular velocity (rotation speed)
        - obs[6]: left leg contact (1.0 if touching ground, 0.0 otherwise)
        - obs[7]: right leg contact (1.0 if touching ground, 0.0 otherwise)
        """
        self.x_position = observation[0]
        self.y_position = observation[1]
        self.x_velocity = observation[2]
        self.y_velocity = observation[3]
        self.angle = observation[4]
        self.angular_velocity = observation[5]
        self.left_leg_contact = observation[6]
        self.right_leg_contact = observation[7]
        
        # Store raw observation for convenience
        self.observation = observation
        
        # Score tracking
        self.score = 0.0
        self.episode_reward = 0.0
        
        # Current action
        self.action = ACTION_NOTHING

    def update(self, observation, reward):
        """Update state with new observation and reward."""
        self.x_position = observation[0]
        self.y_position = observation[1]
        self.x_velocity = observation[2]
        self.y_velocity = observation[3]
        self.angle = observation[4]
        self.angular_velocity = observation[5]
        self.left_leg_contact = observation[6]
        self.right_leg_contact = observation[7]
        self.observation = observation
        self.episode_reward += reward
        self.score = self.episode_reward

    def reset(self, observation):
        """Reset state for a new episode."""
        self.__init__(observation)

def print_state(game):
    """
    Print the current game state to the terminal.
    This function shows all available information about the lander.
    """
    print("--------GAME STATE--------")
    print(f"Position: X={game.x_position:.3f}, Y={game.y_position:.3f}")
    print(f"Velocity: X={game.x_velocity:.3f}, Y={game.y_velocity:.3f}")
    print(f"Angle: {game.angle:.3f} rad ({game.angle * 180 / 3.14159:.1f} deg)")
    print(f"Angular Velocity: {game.angular_velocity:.3f}")
    print(f"Left Leg Contact: {game.left_leg_contact:.1f}")
    print(f"Right Leg Contact: {game.right_leg_contact:.1f}")
    print(f"Score: {game.score:.2f}")
    print(f"Last Action: {game.action}")
    print("--------------------------")

def get_engineered_features(game):   # NEW HELPER FUNCTION TO GET ENG FEAT.
    # Feature 1: predicted horizontal position in 0.5 seconds
    predicted_x = game.x_position + game.x_velocity * 0.5

    # Feature 2: estimated time to ground impact
    if game.y_velocity < -0.01:                       # descending
        time_to_ground = game.y_position / math.fabs(game.y_velocity)
        time_to_ground = min(time_to_ground, 99.0)    # cap at 99 s
    else:
        time_to_ground = 99.0                          # rising or hovering

    # Feature 3: is the tilt getting worse (+1) or better (-1)?
    product = game.angle * game.angular_velocity
    if product > 0:
        tilt_worsening = 1.0
    elif product < 0:
        tilt_worsening = -1.0
    else:
        tilt_worsening = 0.0

    return predicted_x, time_to_ground, tilt_worsening

# TODO: IMPLEMENT HERE THE METHOD TO SAVE DATA TO FILE
def print_line_data(game, next_reward, arff_file, csv_writer):   # CHANGED
    # Compute engineered features for this state
    predicted_x, time_to_ground, tilt_worsening = get_engineered_features(game)

    # Build the full row: 8 raw + 3 engineered + action + next_reward
    row = [
        game.x_position,
        game.y_position,
        game.x_velocity,
        game.y_velocity,
        game.angle,
        game.angular_velocity,
        game.left_leg_contact,
        game.right_leg_contact,
        predicted_x,          # engineered
        time_to_ground,       # engineered
        tilt_worsening,       # engineered
        int(game.action),     # action (integer)
        next_reward,          # regression target
    ]

    # Write ARFF line (action column is integer, rest are floats)
    arff_parts = []
    for i, v in enumerate(row):
        if i == len(row) - 2:          # action column
            arff_parts.append(str(int(v)))
        else:
            arff_parts.append(f"{v:.8f}")
    arff_file.write(",".join(arff_parts) + "\n")
    arff_file.flush()

    # Write CSV line
    csv_row = []
    for i, v in enumerate(row):
        if i == len(row) - 2:
            csv_row.append(int(v))
        else:
            csv_row.append(round(float(v), 8))
    csv_writer.writerow(csv_row)


# TODO: IMPLEMENT HERE THE INTELLIGENT AGENT METHOD
def move_tutorial_1(game):
    """
    Implement your own rule-based agent to land the spacecraft.
    
    This method receives the current game state and must return an action:
    - ACTION_NOTHING (0): Do nothing
    - ACTION_LEFT_ENGINE (1): Fire left orientation engine (rotate clockwise)
    - ACTION_MAIN_ENGINE (2): Fire main engine (slow down descent)
    - ACTION_RIGHT_ENGINE (3): Fire right orientation engine (rotate counter-clockwise)
    
    Goal: Land safely between the two flags on the landing pad.
    - Landing pad is always at coordinates (0, 0)
    - Landing outside the pad is possible but gives less reward
    - Crash (too fast or wrong angle) ends the episode with negative reward
    - Successful landing gives +100 to +140 points
    - Each leg contact gives +10 points
    - Firing main engine costs -0.3 points per frame
    - Firing side engines costs -0.03 points per frame
    
    Tips:
    - Use y_velocity to control descent speed (should be slow when landing)
    - Use angle to keep the lander upright (close to 0)
    - Use x_position and x_velocity to center over the landing pad
    
    YOUR CODE HERE
    """

    x = game.x_position
    y = game.y_position
    vx = game.x_velocity
    vy = game.y_velocity
    ang = game.angle
    ang_v = game.angular_velocity
    left_leg = game.left_leg_contact
    right_leg = game.right_leg_contact
    touched_ground = False

    # Handle vertical speed first (main engine)
    # this slows the descent
    if  y < 0.9 and vy < -0.2:
        return ACTION_MAIN_ENGINE
    # but without left and right engine control it will start leaning to oneside due to initial force
    
    #add angular control while in air only
    if ang > 0.1 and not (left_leg or right_leg):
        return ACTION_RIGHT_ENGINE
    if ang < -0.1 and not (left_leg or right_leg):
        return ACTION_LEFT_ENGINE
    
    # horizontal control on ground only
    if x < -0.15 and (left_leg or right_leg):
        return ACTION_RIGHT_ENGINE
    if x > 0.15 and (left_leg or right_leg):
        return ACTION_LEFT_ENGINE
    
    return ACTION_NOTHING
    

def move_keyboard(keys_pressed):
    """
    Convert keyboard input to action.
    
    Controls:
    - UP arrow or W: Fire main engine
    - LEFT arrow or A: Fire left engine
    - RIGHT arrow or D: Fire right engine
    - No key: Do nothing
    
    Args:
        keys_pressed: pygame key state from pygame.key.get_pressed()
    
    Returns:
        Action integer (0-3)
    """
    if keys_pressed[pygame.K_UP] or keys_pressed[pygame.K_w]:
        return ACTION_MAIN_ENGINE
    elif keys_pressed[pygame.K_LEFT] or keys_pressed[pygame.K_a]:
        return ACTION_LEFT_ENGINE
    elif keys_pressed[pygame.K_RIGHT] or keys_pressed[pygame.K_d]:
        return ACTION_RIGHT_ENGINE
    else:
        return ACTION_NOTHING

def main():
    """Main game loop."""
    print("=" * 50)
    print("LUNAR LANDER - Machine Learning (UC3M)")
    print("=" * 50)
    print("\nInitializing environment...")
    
    # Initialize pygame for keyboard input
    pygame.init()
    
    # Create the environment with human rendering and configured gravity
    env = gym.make(ENV_NAME, gravity=GRAVITY, render_mode="human")
    
    print(f"Environment: {ENV_NAME}")
    print(f"Gravity: {GRAVITY}")
    print(f"Action Space: {env.action_space}")
    print(f"Observation Space: {env.observation_space}")
    
    if USE_AGENT:
        print("\nRunning in AGENT mode (move_tutorial_1)")
    else:
        print("\nRunning in KEYBOARD mode")
        print("Controls (focus on the game window!):")
        print("  W or UP arrow    -> Fire main engine (slow descent)")
        print("  A or LEFT arrow  -> Fire left engine (rotate clockwise)")
        print("  D or RIGHT arrow -> Fire right engine (rotate counter-clockwise)")
        print("  Q or ESC         -> Quit game")
    
    print("\nGoal: Land safely on the pad between the two flags!")
    print("-" * 50)
    
    # Initialize the environment
    observation, info = env.reset()
    game = GameState(observation)
    
    '''
    csv_filename = "lunarlander_log.csv"
    csv_file = open(csv_filename, "a", encoding="utf-8")

    # write header only if file is empty
    if csv_file.tell() == 0:
        csv_file.write(
            "x_position,y_position,x_velocity,y_velocity,angle,angular_velocity,left_leg_contact,right_leg_contact,score\n"
        )
    '''

    # arff file NEW NEW NEW
    base_filename = f"{DATA_SPLIT}_{DATA_MODE}"   # e.g. "training_agent"

    arff_filename = base_filename + ".arff"       # CHANGED
    csv_filename  = base_filename + ".csv"         # NEW

    arff_file = open(arff_filename, "a", encoding="utf-8")

    if arff_file.tell() == 0:
        arff_file.write(f"@relation lunarlander_{base_filename}\n\n")
        # Raw features
        arff_file.write("@attribute x_position numeric\n")
        arff_file.write("@attribute y_position numeric\n")
        arff_file.write("@attribute x_velocity numeric\n")
        arff_file.write("@attribute y_velocity numeric\n")
        arff_file.write("@attribute angle numeric\n")
        arff_file.write("@attribute angular_velocity numeric\n")
        arff_file.write("@attribute left_leg_contact numeric\n")
        arff_file.write("@attribute right_leg_contact numeric\n")
        # Engineered features                      
        arff_file.write("@attribute predicted_x numeric\n")        
        arff_file.write("@attribute time_to_ground numeric\n")     
        arff_file.write("@attribute tilt_worsening numeric\n")     
        # Targets
        arff_file.write("@attribute action {0,1,2,3}\n")
        arff_file.write("@attribute next_reward numeric\n\n")      # NEW (was score)
        arff_file.write("@data\n")
        arff_file.flush()

    raw_csv_file = open(csv_filename, "a", newline="", encoding="utf-8")   
    csv_writer   = csv.writer(raw_csv_file)                                 
    if raw_csv_file.tell() == 0:                                            
        csv_writer.writerow([                                               
            "x_position", "y_position", "x_velocity", "y_velocity",
            "angle", "angular_velocity", "left_leg_contact", "right_leg_contact",
            "predicted_x", "time_to_ground", "tilt_worsening",
            "action", "next_reward",
        ])

    if USE_ML_AGENT:
        ml_model = joblib.load('lunar_lander_tree_model.pkl')

    # FPS controller
    clock = pygame.time.Clock()
    
    episode_count = 0
    running = True
    
    try:
        while running:
            # Handle pygame events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
                        running = False

            if not running:
                break
            
            # Determine action based on USE_AGENT or USE_ML_AGENT variable
            if USE_ML_AGENT:
                # Convert current state into the selected feature representation
                features = [game.x_position, game.y_position, game.x_velocity, game.y_velocity, game.angle, game.angular_velocity, game.left_leg_contact, game.right_leg_contact]
                columns=['x_position', 'y_position', 'x_velocity', 'y_velocity','angle', 'angular_velocity', 'left_leg_contact', 'right_leg_contact']
                current_state = pd.DataFrame([features], columns=columns)

                # Model Prediciotn
                action = ml_model.predict(current_state)[0]
            elif USE_AGENT:
                action = move_tutorial_1(game)
            else:
                keys_pressed = pygame.key.get_pressed()
                action = move_keyboard(keys_pressed)
            
            # Store action in game state
            game.action = action
            # Snapshot state before the step               # CHANGED
            pre_x_position       = game.x_position        
            pre_y_position       = game.y_position        
            pre_x_velocity       = game.x_velocity        
            pre_y_velocity       = game.y_velocity        
            pre_angle            = game.angle             
            pre_angular_velocity = game.angular_velocity  
            pre_left_leg         = game.left_leg_contact  
            pre_right_leg        = game.right_leg_contact 

            
            # Execute action
            observation, reward, terminated, truncated, info = env.step(action)
            # Update game state
            game.update(observation, reward)
                        # Build a temporary object to hold pre-step state for logging
            class _Snap:                                   # NEW
                pass
            snap = _Snap()                                 # NEW
            snap.x_position       = pre_x_position        # NEW
            snap.y_position       = pre_y_position        # NEW
            snap.x_velocity       = pre_x_velocity        # NEW
            snap.y_velocity       = pre_y_velocity        # NEW
            snap.angle            = pre_angle             # NEW
            snap.angular_velocity = pre_angular_velocity  # NEW
            snap.left_leg_contact = pre_left_leg          # NEW
            snap.right_leg_contact= pre_right_leg         # NEW
            snap.action           = action                 # NEW

            # Write the instance: pre-step state + action + reward just received
            print_line_data(snap, reward, arff_file, csv_writer)
            
            # Print state
            print_state(game)
            
            # Check if episode ended
            if terminated or truncated:
                episode_count += 1
                if terminated:
                    if game.score > 0:
                        print(f"\n*** EPISODE {episode_count} COMPLETE! Final Score: {game.score:.2f} ***")
                        if game.left_leg_contact and game.right_leg_contact:
                            print("*** SUCCESSFUL LANDING! ***\n")
                        else:
                            print("*** Landed but not on both legs ***\n")
                    else:
                        print(f"\n*** CRASH! Episode {episode_count} Final Score: {game.score:.2f} ***\n")
                else:
                    print(f"\n*** Episode {episode_count} truncated. Final Score: {game.score:.2f} ***\n")
                
                # Reset environment
                time.sleep(1)
                observation, info = env.reset()
                game.reset(observation)
                print("New episode started!\n")
            
            # Control frame rate
            clock.tick(30)
            
    except KeyboardInterrupt:
        print("\n\nGame interrupted by user.")
    finally:
        env.close()
        try:
            # csv_file.close()
            arff_file.close()
            raw_csv_file.close()

        except Exception:
            pass

        pygame.quit()
        print(f"\nGame ended. Total episodes: {episode_count}")
        print("Thank you for playing!")

if __name__ == "__main__":
    main()
