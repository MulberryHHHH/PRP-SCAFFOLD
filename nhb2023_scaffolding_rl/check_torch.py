import importlib.util as u
print('torch', u.find_spec('torch') is not None)
