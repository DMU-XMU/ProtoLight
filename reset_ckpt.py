import os 
import shutil

# Delete the ckpt folder
def delete_ckpt():
    if os.path.exists('ckpt'):
        shutil.rmtree('ckpt')
        print('ckpt deleted')
    else:
        print('ckpt not found')

    if not os.path.exists('ckpt'):
        os.makedirs('ckpt')

if __name__ == '__main__':
    delete_ckpt()
